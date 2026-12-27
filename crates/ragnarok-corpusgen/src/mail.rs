//! Message model + RFC-822 rendering for the synthetic corpus.
//!
//! A message body is a sequence of [`BodyPara`]s: `Own` paragraphs
//! (freshly generated text) and `Quote` paragraphs (a copy of a
//! paragraph from an earlier message, rendered with `>` prefixes for
//! `Gt` style, plain for `Outlook`, interleaved for `Inline`). The
//! quote edges are the ground truth R3 dedup is measured against.

use crate::content::{decorate, render_template, Entities};
use chrono::{DateTime, Datelike, Duration, Utc};
use rand::Rng;
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum QuoteStyle {
    /// Classic `>`-prefixed quoting, depth accumulates per nesting.
    Gt,
    /// Interleaved bare quotes (no markers): the documented
    /// undetectable inline limitation.
    Inline,
    /// Interleaved `>`-marked quotes (#67): detectable inline-reply
    /// traffic so R3.5 pairing / dedup are exercised at corpus scale.
    InlineMarker,
    /// Outlook-style: attribution line, no `>` prefixes.
    Outlook,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum BodyParaKind {
    Own,
    Quote,
}

/// One semantic paragraph of a message body, in rendered order.
#[derive(Debug, Clone, Serialize)]
pub struct BodyPara {
    /// 0 for own paragraphs; `>`-depth for quotes (0 for outlook).
    pub depth: u32,
    /// Template-render index for own paragraphs (debug aid).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_id: Option<u64>,
    /// Immediate source for quotes: (message index, paragraph index).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_msg: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_para: Option<usize>,
    /// Resolved original own-paragraph for quotes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin_msg: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin_para: Option<usize>,
    /// Rendered text WITHOUT quote prefixes (the quoted content itself).
    pub text: String,
    /// Entity ids mentioned by this paragraph.
    pub entities: Vec<String>,
}

impl BodyPara {
    pub fn own(text: String, text_id: u64, entities: Vec<String>) -> Self {
        Self {
            depth: 0,
            text_id: Some(text_id),
            source_msg: None,
            source_para: None,
            origin_msg: None,
            origin_para: None,
            text,
            entities,
        }
    }

    /// Quote of `src` paragraph. `depth` is the `>` count the renderer
    /// must emit (parent quote depth + 1 for gt; 0 for outlook).
    pub fn quote(
        src_text: &str,
        src_entities: &[String],
        depth: u32,
        msg: usize,
        para: usize,
        origin: Option<(usize, usize)>,
    ) -> Self {
        Self {
            depth,
            text_id: None,
            source_msg: Some(msg),
            source_para: Some(para),
            origin_msg: origin.map(|o| o.0),
            origin_para: origin.map(|o| o.1),
            text: src_text.to_string(),
            entities: src_entities.to_vec(),
        }
    }

    pub fn is_quote(&self) -> bool {
        self.text_id.is_none()
    }
}

#[derive(Debug)]
pub struct Message {
    /// RFC-5322 Message-ID without angle brackets.
    pub message_id: String,
    /// Index into the corpus message list; None for thread roots.
    pub parent: Option<usize>,
    pub style: QuoteStyle,
    pub subject: String,
    pub from: usize,
    pub to: Vec<usize>,
    pub cc: Vec<usize>,
    pub date: DateTime<Utc>,
    pub folder: String, // "INBOX" | "Sent" | "Projects" | "Archive"
    pub seen: bool,
    pub html_twin: bool,
    pub attachment: bool,
    pub body: Vec<BodyPara>,
    /// Unique maildir filename stem.
    pub uniq: String,
}

/// Render the plain-text body: own paragraphs bare, quotes with
/// `depth` `>` prefixes (gt), bare text (inline/outlook). For
/// `Outlook` style `attribution` ("Am … schrieb …:") is emitted right
/// before the first quoted paragraph — that is where real clients put
/// it.
pub fn render_body(body: &[BodyPara], style: QuoteStyle, attribution: Option<&str>) -> String {
    let mut out = String::new();
    let mut first = true;
    let mut prev_quote = false;
    let mut attr_pending = attribution.is_some();
    for p in body {
        if !first {
            // quote→quote separators carry the `>` marker on the blank
            // line, like real clients emit
            if p.is_quote()
                && prev_quote
                && matches!(style, QuoteStyle::Gt | QuoteStyle::InlineMarker)
            {
                out.push_str("\r\n");
                out.push_str(&">".repeat(p.depth.max(1) as usize));
                out.push_str("\r\n");
            } else {
                out.push_str("\r\n\r\n");
            }
        }
        first = false;
        prev_quote = p.is_quote();
        if p.is_quote() {
            if attr_pending {
                out.push_str(attribution.unwrap());
                out.push_str("\r\n\r\n");
                attr_pending = false;
            }
            match style {
                QuoteStyle::Gt | QuoteStyle::InlineMarker => {
                    let prefix = ">".repeat(p.depth.max(1) as usize) + " ";
                    for (i, line) in p.text.lines().enumerate() {
                        if i > 0 {
                            out.push_str("\r\n");
                        }
                        out.push_str(&prefix);
                        out.push_str(line);
                    }
                }
                _ => {
                    // bare inline + outlook render quoted text unprefixed
                    out.push_str(&p.text);
                }
            }
        } else {
            out.push_str(&p.text);
        }
    }
    out
}

/// Simple HTML twin: paragraphs as <p>, quote paragraphs in
/// <blockquote>. Not a faithful HTML mail — just enough for the
/// multipart/alternative path to be exercised.
pub fn render_html_twin(body: &[BodyPara], style: QuoteStyle) -> String {
    let mut out = String::from("<!DOCTYPE html>\r\n<html><body>\r\n");
    for p in body {
        let esc = html_escape(&p.text);
        if p.is_quote() && matches!(style, QuoteStyle::Gt | QuoteStyle::InlineMarker) {
            out.push_str("<blockquote>");
        }
        for line in esc.lines() {
            out.push_str("<p>");
            out.push_str(line);
            out.push_str("</p>\r\n");
        }
        if p.is_quote() && matches!(style, QuoteStyle::Gt | QuoteStyle::InlineMarker) {
            out.push_str("</blockquote>\r\n");
        }
    }
    out.push_str("</body></html>\r\n");
    out
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn rfc2822(d: DateTime<Utc>) -> String {
    d.format("%a, %d %b %Y %H:%M:%S +0000").to_string()
}

const BOUNDARY_ALT: &str = "=ragnarok-alt-9f2c";
const BOUNDARY_MIX: &str = "=ragnarok-mix-4b1d";

/// Render the complete `.eml` file contents for `msg`.
/// `references` is the full ancestor chain (root first, parent last).
/// `attribution` is the outlook-style "Am … schrieb …:" line, placed
/// before the first quoted paragraph by [`render_body`].
pub fn render_eml(
    msg: &Message,
    persons: &[crate::content::Person],
    references: &[String],
    attribution: Option<&str>,
) -> String {
    let from = &persons[msg.from];
    let to = msg
        .to
        .iter()
        .map(|&i| persons[i].email.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let cc = if msg.cc.is_empty() {
        String::new()
    } else {
        format!(
            "Cc: {}\r\n",
            msg.cc
                .iter()
                .map(|&i| persons[i].email.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let body_text = render_body(&msg.body, msg.style, attribution);
    let in_reply = msg
        .parent
        .map(|_| {
            // parent message id is references.last()
            references
                .last()
                .map(|r| format!("In-Reply-To: <{r}>\r\n"))
                .unwrap_or_default()
        })
        .unwrap_or_default();
    let refs = if references.is_empty() {
        String::new()
    } else {
        format!(
            "References: {}\r\n",
            references
                .iter()
                .map(|r| format!("<{r}>"))
                .collect::<Vec<_>>()
                .join(" ")
        )
    };

    let mut out = String::new();
    out.push_str(&format!("From: {} <{}>\r\n", from.name, from.email));
    out.push_str(&format!("To: {to}\r\n"));
    out.push_str(&cc);
    out.push_str(&format!("Subject: {}\r\n", msg.subject));
    out.push_str(&format!("Date: {}\r\n", rfc2822(msg.date)));
    out.push_str(&format!("Message-ID: <{}>\r\n", msg.message_id));
    out.push_str(&in_reply);
    out.push_str(&refs);
    out.push_str("MIME-Version: 1.0\r\n");

    let has_alt = msg.html_twin;
    let has_att = msg.attachment;
    if !has_alt && !has_att {
        out.push_str("Content-Type: text/plain; charset=utf-8\r\n\r\n");
        out.push_str(&body_text);
        return out;
    }
    if has_alt && !has_att {
        out.push_str(&format!(
            "Content-Type: multipart/alternative; boundary=\"{BOUNDARY_ALT}\"\r\n\r\n\
             --{BOUNDARY_ALT}\r\nContent-Type: text/plain; charset=utf-8\r\n\r\n{body_text}\r\n\
             --{BOUNDARY_ALT}\r\nContent-Type: text/html; charset=utf-8\r\n\r\n{}\r\n\
             --{BOUNDARY_ALT}--\r\n",
            render_html_twin(&msg.body, msg.style)
        ));
        return out;
    }
    // multipart/mixed, optionally with an alternative inside
    out.push_str(&format!(
        "Content-Type: multipart/mixed; boundary=\"{BOUNDARY_MIX}\"\r\n\r\n"
    ));
    if has_alt {
        out.push_str(&format!(
            "--{BOUNDARY_MIX}\r\nContent-Type: multipart/alternative; boundary=\"{BOUNDARY_ALT}\"\r\n\r\n\
             --{BOUNDARY_ALT}\r\nContent-Type: text/plain; charset=utf-8\r\n\r\n{body_text}\r\n\
             --{BOUNDARY_ALT}\r\nContent-Type: text/html; charset=utf-8\r\n\r\n{}\r\n\
             --{BOUNDARY_ALT}--\r\n",
            render_html_twin(&msg.body, msg.style)
        ));
    } else {
        out.push_str(&format!(
            "--{BOUNDARY_MIX}\r\nContent-Type: text/plain; charset=utf-8\r\n\r\n{body_text}\r\n"
        ));
    }
    // small deterministic text attachment
    let att_name = format!("attachment-{}.txt", msg.message_id.len());
    out.push_str(&format!(
        "--{BOUNDARY_MIX}\r\nContent-Type: text/plain; name=\"{att_name}\"\r\n\
         Content-Disposition: attachment; filename=\"{att_name}\"\r\n\
         Content-Transfer-Encoding: base64\r\n\r\n"
    ));
    out.push_str(&b64(&format!(
        "Generated attachment for {} — see thread for context.\r\n",
        msg.subject
    )));
    out.push_str(&format!("\r\n--{BOUNDARY_MIX}--\r\n"));
    out
}

/// Minimal base64 for short ASCII strings (no padding edge cases —
/// input is always ASCII text).
fn b64(s: &str) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let b = s.as_bytes();
    let mut out = String::new();
    for chunk in b.chunks(3) {
        let n = chunk.iter().fold(0u32, |a, &c| (a << 8) | c as u32) << (8 * (3 - chunk.len()));
        out.push(T[((n >> 18) & 63) as usize] as char);
        out.push(T[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            T[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            T[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// Build own paragraphs for a new message: `n_paras` template renders.
pub fn own_paragraphs(
    rng: &mut impl Rng,
    entities: &Entities,
    lang: &str,
    n_paras: usize,
    next_text_id: &mut u64,
    base_date: DateTime<Utc>,
) -> Vec<BodyPara> {
    use crate::content::TEMPLATES;
    let mut out = Vec::new();
    let pool: Vec<&(&str, &str, &str)> = TEMPLATES.iter().filter(|(l, _, _)| *l == lang).collect();
    for _ in 0..n_paras {
        let (_, _, tpl) = pool[rng.gen_range(0..pool.len())];
        let day = base_date.day();
        let month = base_date.month();
        let (text, ents) = render_template(lang, "", tpl, entities, rng, day, month);
        let (text, ents) = decorate(rng, entities, lang, text, ents);
        *next_text_id += 1;
        out.push(BodyPara::own(text, *next_text_id, ents));
    }
    out
}

/// Quote every paragraph of `parent_body`. `Gt` replies nest one
/// level deeper per generation; inline/outlook flatten to depth 0/1 —
/// the truth edges carry the structure either way.
pub fn quote_all(parent_idx: usize, parent_body: &[BodyPara], style: QuoteStyle) -> Vec<BodyPara> {
    parent_body
        .iter()
        .enumerate()
        .map(|(pi, p)| {
            let origin = if p.is_quote() {
                p.origin_msg.zip(p.origin_para)
            } else {
                Some((parent_idx, pi))
            };
            let depth = match style {
                QuoteStyle::Gt => p.depth + 1,
                QuoteStyle::Inline | QuoteStyle::InlineMarker => 1,
                QuoteStyle::Outlook => 0,
            };
            BodyPara::quote(&p.text, &p.entities, depth, parent_idx, pi, origin)
        })
        .collect()
}

/// Quote a subset of parent paragraphs (inline style). `depth` is 0
/// for bare inline quotes and 1 for marker-based inline replies (#67).
pub fn quote_some(
    rng: &mut impl Rng,
    parent_idx: usize,
    parent_body: &[BodyPara],
    depth: u32,
) -> Vec<(usize, BodyPara)> {
    let mut idxs: Vec<usize> = (0..parent_body.len()).collect();
    for i in (1..idxs.len()).rev() {
        let j = rng.gen_range(0..=i);
        idxs.swap(i, j);
    }
    let take = rng.gen_range(1..=idxs.len().min(4));
    idxs.truncate(take);
    idxs.sort_unstable();
    idxs.into_iter()
        .map(|pi| {
            let p = &parent_body[pi];
            let origin = if p.is_quote() {
                p.origin_msg.zip(p.origin_para)
            } else {
                Some((parent_idx, pi))
            };
            (
                pi,
                BodyPara::quote(&p.text, &p.entities, depth, parent_idx, pi, origin),
            )
        })
        .collect()
}

pub fn random_date(rng: &mut impl Rng, base: DateTime<Utc>) -> DateTime<Utc> {
    base + Duration::hours(rng.gen_range(1..72)) + Duration::minutes(rng.gen_range(0..60))
}

pub fn subject_for(style: QuoteStyle, base_subject: &str, lang: &str) -> String {
    let prefix = match (style, lang) {
        (_, "de") if matches!(style, QuoteStyle::Outlook) => "AW: ",
        (_, "de") => "AW: ",
        (QuoteStyle::Outlook, _) => "RE: ",
        _ => "Re: ",
    };
    // strip existing reply prefixes for nested subjects
    let clean = base_subject
        .trim_start_matches("Re: ")
        .trim_start_matches("AW: ")
        .to_string();
    format!("{prefix}{clean}")
}
