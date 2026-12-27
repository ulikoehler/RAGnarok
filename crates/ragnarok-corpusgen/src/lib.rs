//! `ragnarok-corpusgen` — deterministic synthetic corpus generator
//! (R0.3).
//!
//! Produces a maildir-style `.eml` corpus with realistic threading,
//! `>`-quote nesting, inline replies (bare `inline` and detectable
//! `inline_marker` styles, #67), Outlook-style quotes,
//! multipart/alternative HTML twins and occasional text attachments,
//! plus a `docs/` tree of markdown/code/text filesystem documents —
//! and `corpus-truth.json`, the ground truth every quote edge points
//! into (consumed by R3 dedup measurements and R0.2 golden-set
//! authoring).
//!
//! Same seed ⇒ byte-identical corpus (single `StdRng` stream,
//! sequential writes, no wall-clock or hashmap iteration anywhere).

pub mod content;
pub mod mail;

use chrono::Datelike;
use content::{build_entities, Entities};
use mail::{
    own_paragraphs, quote_all, quote_some, render_eml, subject_for, BodyPara, Message, QuoteStyle,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Corpus size presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Profile {
    /// ~200 messages — fast iteration, parser tests.
    Small,
    /// ~1 500 messages — the CI/eval profile (R0.2 budget).
    Ci,
    /// ~5 000 messages / ~50 MB — the "realistic" profile.
    Full,
}

impl Profile {
    pub fn messages(self) -> usize {
        match self {
            Profile::Small => 200,
            Profile::Ci => 1_500,
            Profile::Full => 5_000,
        }
    }
    pub fn fs_docs(self) -> usize {
        match self {
            Profile::Small => 30,
            Profile::Ci => 150,
            Profile::Full => 400,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CorpusConfig {
    pub profile: Profile,
    pub seed: u64,
    pub out_dir: PathBuf,
}

impl Default for CorpusConfig {
    fn default() -> Self {
        Self {
            profile: Profile::Ci,
            seed: 0x52A0_3C0E,
            out_dir: PathBuf::from("corpus"),
        }
    }
}

// ---------- ground truth ----------

#[derive(Debug, Serialize)]
pub struct TruthPara {
    pub i: usize,
    pub depth: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_id: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_msg: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_para: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin_msg: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin_para: Option<usize>,
    pub entities: Vec<String>,
    /// Rendered paragraph text (may contain internal blank lines —
    /// R3.6 audits re-split it into segmenter-aligned fragments).
    pub text: String,
}

#[derive(Debug, Serialize)]
pub struct TruthDoc {
    /// Corpus-relative path (`maildir/cur/…` or `docs/…`).
    pub path: String,
    pub kind: String, // "email" | "fs"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub style: Option<QuoteStyle>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub folder: Option<String>,
    /// Semantic paragraphs in rendered order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paragraphs: Vec<TruthPara>,
    /// All entity ids mentioned anywhere in the doc.
    pub entities: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct TruthStats {
    pub messages: usize,
    pub threads: usize,
    pub fs_docs: usize,
    pub bytes: u64,
    pub own_paragraphs: usize,
    pub quote_paragraphs: usize,
    pub quote_edges: usize,
    /// Fraction of own-paragraph texts that collide with a *different*
    /// generated paragraph (must stay < 1 % — see issue R0.3).
    pub accidental_duplicate_rate: f64,
}

#[derive(Debug, Serialize)]
pub struct CorpusTruth {
    pub schema: u32,
    pub profile: String,
    pub seed: u64,
    pub entities: Entities,
    pub documents: Vec<TruthDoc>,
    pub stats: TruthStats,
}

pub struct Generated {
    pub truth: CorpusTruth,
    pub bytes_written: u64,
}

// ---------- generation ----------

const FOLDERS: &[&str] = &["INBOX", "Sent", "Projects", "Archive"];

/// Deterministically generate the whole corpus into `cfg.out_dir`
/// and return the ground truth (also written to
/// `<out>/corpus-truth.json`).
pub fn generate(cfg: &CorpusConfig) -> anyhow::Result<Generated> {
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let entities = build_entities(&mut rng);
    let out = &cfg.out_dir;
    // Clean only generator-owned paths — rerunning into a used dir must
    // not leave stale files from a different seed/profile behind.
    for d in ["maildir", "docs", "corpus-truth.json"] {
        let p = out.join(d);
        if p.is_dir() {
            std::fs::remove_dir_all(&p)?;
        } else if p.exists() {
            std::fs::remove_file(&p)?;
        }
    }
    for d in [
        "maildir/new",
        "maildir/cur",
        "maildir/tmp",
        "maildir/.Sent/new",
        "maildir/.Sent/cur",
        "maildir/.Projects/new",
        "maildir/.Projects/cur",
        "maildir/.Archive/new",
        "maildir/.Archive/cur",
        "docs",
    ] {
        std::fs::create_dir_all(out.join(d))?;
    }

    let n_msgs = cfg.profile.messages();
    let base =
        chrono::DateTime::parse_from_rfc3339("2024-01-02T08:00:00Z")?.with_timezone(&chrono::Utc);
    let mut messages: Vec<Message> = Vec::with_capacity(n_msgs);
    let mut docs: Vec<TruthDoc> = Vec::new();
    let mut bytes = 0u64;
    let mut next_text_id = 0u64;
    let mut threads = 0usize;

    // --- maildir messages -------------------------------------------------
    // Walk threads: pick a root, then a random chain length.
    while messages.len() < n_msgs {
        // thread root
        let root_idx = messages.len();
        let lang = content::random_lang(&mut rng);
        let n_paras = rng.gen_range(2..=4);
        let body = own_paragraphs(&mut rng, &entities, lang, n_paras, &mut next_text_id, base);
        let subject = pick_subject(&mut rng, &entities, lang);
        let from = rng.gen_range(0..entities.persons.len());
        let n_to = 1 + rng.gen_range(0..2);
        let msg = Message {
            message_id: format!("{root_idx}.{:08x}@corpus", rng.gen::<u32>()),
            parent: None,
            style: QuoteStyle::Gt,
            subject: subject.clone(),
            from,
            to: pick_recipients(&mut rng, &entities, from, n_to),
            cc: if rng.gen_bool(0.2) {
                pick_recipients(&mut rng, &entities, from, 1)
            } else {
                vec![]
            },
            date: mail::random_date(&mut rng, base),
            folder: FOLDERS[rng.gen_range(0..FOLDERS.len())].to_string(),
            seen: rng.gen_bool(0.7),
            html_twin: rng.gen_bool(0.3),
            attachment: rng.gen_bool(0.06),
            body,
            uniq: format!(
                "{:x}.M{:06x}.{:x}.host",
                rng.gen::<u32>(),
                rng.gen::<u32>() & 0xffffff,
                messages.len()
            ),
        };
        messages.push(msg);
        threads += 1;

        // replies: chain length 0..=11 more messages (avg ~4)
        let chain = rng.gen_range(0..=11usize.min(n_msgs - messages.len()));
        let mut prev_idx = root_idx;
        for _ in 0..chain {
            if messages.len() >= n_msgs {
                break;
            }
            let parent_idx = prev_idx;
            let parent = &messages[parent_idx];
            let style = match rng.gen_range(0..100) {
                0..=69 => QuoteStyle::Gt,
                70..=79 => QuoteStyle::Inline,
                80..=89 => QuoteStyle::InlineMarker,
                _ => QuoteStyle::Outlook,
            };
            let lang = content::random_lang(&mut rng);
            let n_own = rng.gen_range(1..=3);
            let mut body: Vec<BodyPara> = Vec::new();
            // interleave own/quotes for inline; own-then-quotes otherwise
            match style {
                QuoteStyle::Inline | QuoteStyle::InlineMarker => {
                    let depth = if style == QuoteStyle::InlineMarker {
                        1
                    } else {
                        0
                    };
                    let quotes = quote_some(&mut rng, parent_idx, &parent.body, depth);
                    let mut qi = quotes.into_iter().peekable();
                    for _ in 0..n_own {
                        body.extend(own_paragraphs(
                            &mut rng,
                            &entities,
                            lang,
                            1,
                            &mut next_text_id,
                            base,
                        ));
                        if let Some((_, q)) = qi.next() {
                            body.push(q);
                        }
                    }
                    body.extend(qi.map(|(_, q)| q));
                }
                _ => {
                    body.extend(own_paragraphs(
                        &mut rng,
                        &entities,
                        lang,
                        n_own,
                        &mut next_text_id,
                        base,
                    ));
                    body.extend(quote_all(parent_idx, &parent.body, style));
                }
            }
            let from = rng.gen_range(0..entities.persons.len());
            // reply goes to the parent author + maybe others
            let mut to = vec![parent.from];
            if rng.gen_bool(0.4) {
                to.extend(pick_recipients(&mut rng, &entities, from, 1));
            }
            to.sort_unstable();
            to.dedup();
            let subject = subject_for(style, &parent.subject, lang);
            let msg = Message {
                message_id: format!(
                    "{}.m{:06x}@corpus",
                    messages.len(),
                    rng.gen::<u32>() & 0xffffff
                ),
                parent: Some(parent_idx),
                style,
                subject,
                from,
                to,
                cc: if rng.gen_bool(0.15) {
                    pick_recipients(&mut rng, &entities, from, 1)
                } else {
                    vec![]
                },
                date: mail::random_date(&mut rng, parent.date + chrono::Duration::hours(1)),
                folder: parent.folder.clone(),
                seen: rng.gen_bool(0.7),
                html_twin: rng.gen_bool(0.3),
                attachment: rng.gen_bool(0.06),
                body,
                uniq: format!(
                    "{:x}.M{:06x}.{:x}.host",
                    rng.gen::<u32>(),
                    rng.gen::<u32>() & 0xffffff,
                    messages.len()
                ),
            };
            messages.push(msg);
            prev_idx = messages.len() - 1;
        }
    }

    // --- render + write messages ------------------------------------------
    for (idx, msg) in messages.iter().enumerate() {
        let references = ancestor_chain(&messages, idx);
        // Outlook attribution: "Am <date> schrieb <name>:" / "On <date>,
        // <name> wrote:" — language follows the *parent author's* lang
        // (the person being quoted), which is the realistic convention.
        let attribution = msg
            .parent
            .filter(|_| msg.style == QuoteStyle::Outlook)
            .map(|p| {
                let parent = &messages[p];
                let pname = &entities.persons[parent.from].name;
                if entities.persons[parent.from].lang == "de" {
                    format!(
                        "Am {} schrieb {}:",
                        parent.date.format("%d.%m.%Y um %H:%M"),
                        pname
                    )
                } else {
                    format!(
                        "On {}, {} wrote:",
                        parent.date.format("%b %d, %Y at %H:%M"),
                        pname
                    )
                }
            });
        let eml = render_eml(msg, &entities.persons, &references, attribution.as_deref());
        bytes += eml.len() as u64;
        write_message(out, msg, &eml)?;
        docs.push(truth_doc_for(&messages, msg));
    }

    // --- filesystem docs ---------------------------------------------------
    let fs_count = cfg.profile.fs_docs();
    for n in 0..fs_count {
        let (path, kind, text, ents) = fs_doc(&mut rng, &entities, n, base);
        let full = out.join(&path);
        if let Some(parent) = full.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&full, &text)?;
        bytes += text.len() as u64;
        docs.push(TruthDoc {
            path,
            kind: kind.into(),
            message_id: None,
            style: None,
            folder: None,
            paragraphs: vec![],
            entities: ents,
        });
    }

    // --- accidental duplicate measurement ---------------------------------
    // Own-paragraph texts that appear under >1 distinct text_id are
    // "accidental" duplicates (quotes are excluded — they are the
    // intended duplicates).
    let mut own_texts: HashMap<&str, Vec<u64>> = HashMap::new();
    // We no longer retain paragraph text in Message after render — but
    // BodyPara.text is still there. Collect from messages.
    for m in &messages {
        for p in &m.body {
            if !p.is_quote() {
                if let Some(tid) = p.text_id {
                    own_texts.entry(p.text.as_str()).or_default().push(tid);
                }
            }
        }
    }
    let total_own = own_texts.values().map(|v| v.len()).sum::<usize>();
    let dup_own: usize = own_texts
        .values()
        .filter(|ids| {
            let mut u = (*ids).clone();
            u.sort_unstable();
            u.dedup();
            u.len() > 1
        })
        .map(|v| v.len())
        .sum();
    let accidental_duplicate_rate = if total_own == 0 {
        0.0
    } else {
        dup_own as f64 / total_own as f64
    };

    let truth = CorpusTruth {
        schema: 1,
        profile: format!("{:?}", cfg.profile).to_lowercase(),
        seed: cfg.seed,
        entities,
        documents: docs,
        stats: TruthStats {
            messages: messages.len(),
            threads,
            fs_docs: fs_count,
            bytes,
            own_paragraphs: total_own,
            quote_paragraphs: messages
                .iter()
                .map(|m| m.body.iter().filter(|p| p.is_quote()).count())
                .sum(),
            quote_edges: messages
                .iter()
                .flat_map(|m| m.body.iter())
                .filter(|p| p.source_msg.is_some())
                .count(),
            accidental_duplicate_rate,
        },
    };
    let truth_json = serde_json::to_string_pretty(&truth)?;
    std::fs::write(out.join("corpus-truth.json"), &truth_json)?;
    Ok(Generated {
        truth,
        bytes_written: bytes,
    })
}

fn pick_subject(rng: &mut impl Rng, entities: &Entities, lang: &str) -> String {
    let topics: &[&str] = if lang == "de" {
        &[
            "Projekt-Update",
            "Rechnung",
            "Server-Wartung",
            "Meeting",
            "Angebot",
        ]
    } else {
        &[
            "Project update",
            "Invoice question",
            "Server maintenance",
            "Meeting notes",
            "Quote request",
        ]
    };
    let t = topics[rng.gen_range(0..topics.len())];
    if rng.gen_bool(0.4) {
        format!(
            "{t} — {}",
            entities
                .project(rng.gen_range(0..entities.projects.len()))
                .name
        )
    } else {
        t.to_string()
    }
}

fn pick_recipients(
    rng: &mut impl Rng,
    entities: &Entities,
    exclude: usize,
    n: usize,
) -> Vec<usize> {
    let mut out = Vec::new();
    for _ in 0..n * 3 {
        if out.len() >= n {
            break;
        }
        let i = rng.gen_range(0..entities.persons.len());
        if i != exclude && !out.contains(&i) {
            out.push(i);
        }
    }
    out
}

/// message-id chain root→…→parent of `idx` (excluding idx itself).
fn ancestor_chain(messages: &[Message], idx: usize) -> Vec<String> {
    let mut chain = Vec::new();
    let mut cur = messages[idx].parent;
    while let Some(p) = cur {
        chain.push(messages[p].message_id.clone());
        cur = messages[p].parent;
    }
    chain.reverse();
    chain
}

fn write_message(out: &Path, msg: &Message, eml: &str) -> anyhow::Result<()> {
    // folder → maildir dir; replies in `cur` (mostly), roots in `new`/`cur`
    let dir = match msg.folder.as_str() {
        "Sent" => "maildir/.Sent",
        "Projects" => "maildir/.Projects",
        "Archive" => "maildir/.Archive",
        _ => "maildir",
    };
    let sub = if msg.parent.is_some() || msg.seen {
        "cur"
    } else {
        "new"
    };
    let flags = if sub == "cur" && msg.seen {
        ":2,S"
    } else if sub == "cur" {
        ":2,"
    } else {
        ""
    };
    let name = format!("{}{}", msg.uniq, flags);
    std::fs::write(out.join(dir).join(sub).join(name), eml)?;
    Ok(())
}

fn truth_doc_for(messages: &[Message], msg: &Message) -> TruthDoc {
    let dir = match msg.folder.as_str() {
        "Sent" => "maildir/.Sent",
        "Projects" => "maildir/.Projects",
        "Archive" => "maildir/.Archive",
        _ => "maildir",
    };
    let sub = if msg.parent.is_some() || msg.seen {
        "cur"
    } else {
        "new"
    };
    let flags = if sub == "cur" && msg.seen {
        ":2,S"
    } else if sub == "cur" {
        ":2,"
    } else {
        ""
    };
    let path = format!("{dir}/{sub}/{}{flags}", msg.uniq);
    // resolve message-id placeholders in quote edges to real ids
    let paragraphs = msg
        .body
        .iter()
        .enumerate()
        .map(|(i, p)| TruthPara {
            i,
            depth: p.depth,
            text_id: p.text_id,
            source_msg: p.source_msg.map(|m| messages[m].message_id.clone()),
            source_para: p.source_para,
            origin_msg: p.origin_msg.map(|m| messages[m].message_id.clone()),
            origin_para: p.origin_para,
            entities: p.entities.clone(),
            text: p.text.clone(),
        })
        .collect();
    let mut ents: Vec<String> = msg.body.iter().flat_map(|p| p.entities.clone()).collect();
    ents.sort();
    ents.dedup();
    TruthDoc {
        path,
        kind: "email".into(),
        message_id: Some(msg.message_id.clone()),
        style: Some(msg.style),
        folder: Some(msg.folder.clone()),
        paragraphs,
        entities: ents,
    }
}

// ---------- filesystem docs ----------------------------------------------

fn fs_doc(
    rng: &mut impl Rng,
    entities: &Entities,
    n: usize,
    base: chrono::DateTime<chrono::Utc>,
) -> (String, &'static str, String, Vec<String>) {
    let lang = content::random_lang(rng);
    let topic_idx = rng.gen_range(0..5);
    let project = entities.project(rng.gen_range(0..entities.projects.len()));
    let person = entities.person(rng.gen_range(0..entities.persons.len()));
    let day = base.day() + (n as u32 % 27);
    let month = base.month();
    let mut ents = vec![project.id.clone(), person.id.clone()];
    let mut paras = Vec::new();
    let n_paras = rng.gen_range(3..8);
    for _ in 0..n_paras {
        // reuse the mail paragraph bank — topical overlap is realistic
        let tpls: Vec<&(&str, &str, &str)> = content::TEMPLATES
            .iter()
            .filter(|(l, _, _)| *l == lang)
            .collect();
        let (_, _, tpl) = tpls[rng.gen_range(0..tpls.len())];
        let (text, e) = content::render_template(lang, "", tpl, entities, rng, day, month);
        let (text, e) = content::decorate(rng, entities, lang, text, e);
        ents.extend(e);
        paras.push(text);
    }
    ents.sort();
    ents.dedup();
    let body = paras.join("\n\n");
    match topic_idx {
        0 => (
            format!("docs/notes/note-{n:04}.md"),
            "markdown",
            format!("# {}\n\n{body}\n", project.name),
            ents,
        ),
        1 => (
            format!("docs/code/module_{n:03}.rs"),
            "code",
            format!(
                "// {} — notes for {}\nfn generated_{n}() {{}}\n\n// {body}\n",
                project.name, person.name
            ),
            ents,
        ),
        2 => (
            format!("docs/code/script_{n:03}.py"),
            "code",
            format!("# {}\n# {}\nprint('generated')\n", project.name, body),
            ents,
        ),
        3 => (
            format!("docs/txt/document-{n:04}.txt"),
            "text",
            format!("{body}\n"),
            ents,
        ),
        _ => (
            format!("docs/notes/memo-{n:04}.md"),
            "markdown",
            format!(
                "## Minutes — {}\n\n- {}\n\n{body}\n",
                project.name, person.name
            ),
            ents,
        ),
    }
}
