use super::Parser;
use mail_parser::{MessageParser, MimeHeaders};
use ragnarok_core::{AttachmentRef, DocType, Error, ParsedDocument, Result, TextBlock};
use std::path::Path;

/// RFC-822 `.eml` / `.msg` / `.mbox` parser via `mail-parser`.
/// Headers land in `metadata`; text and HTML bodies become blocks
/// (HTML is indexed for text; attachments are recorded as references).
pub struct EmailParser;

impl Parser for EmailParser {
    fn extensions(&self) -> &'static [&'static str] {
        &["eml", "msg", "mbox"]
    }

    fn doc_type(&self) -> DocType {
        DocType::Email
    }

    fn parse(&self, path: &Path, bytes: &[u8]) -> Result<ParsedDocument> {
        let msg = MessageParser::default().parse(bytes).ok_or_else(|| {
            Error::parse(path.display().to_string(), "not a valid RFC-822 message")
        })?;
        let mut doc = ParsedDocument::new(path.display().to_string(), DocType::Email);

        if let Some(s) = msg.subject() {
            doc.metadata.insert("subject".into(), s.to_string());
        }
        if let Some(from) = msg.from().and_then(|a| a.first()) {
            doc.metadata.insert(
                "from".into(),
                match (from.name(), from.address()) {
                    (Some(n), Some(a)) => format!("{n} <{a}>"),
                    (_, Some(a)) => a.to_string(),
                    (Some(n), None) => n.to_string(),
                    _ => String::new(),
                },
            );
        }
        // every recipient, not just the first — scope predicates on
        // `emailTo` must see them all
        let to: Vec<String> = msg
            .to()
            .into_iter()
            .flat_map(|a| a.iter())
            .filter_map(|a| a.address().map(str::to_owned))
            .collect();
        if !to.is_empty() {
            doc.metadata.insert("to".into(), to.join(", "));
        }
        if let Some(d) = msg.date() {
            doc.metadata
                .insert("date".into(), d.to_timestamp().to_string());
        }

        // Threading headers (R3.1): bare msg-ids without angle brackets,
        // stored under the same bare-key convention as subject/from/to.
        // `references` keeps RFC 5322 ancestry order (oldest first);
        // list-valued headers serialize as a JSON array — the metadata
        // map is HashMap<String,String>, so the array is a string.
        if let Some(id) = msg.message_id().and_then(first_msg_id) {
            doc.metadata.insert("message_id".into(), id);
        }
        let in_reply_to = msg_id_list(&header_texts(msg.in_reply_to()));
        if !in_reply_to.is_empty() {
            doc.metadata.insert(
                "in_reply_to".into(),
                serde_json::to_string(&in_reply_to).unwrap_or_default(),
            );
        }
        let references = msg_id_list(&header_texts(msg.references()));
        if !references.is_empty() {
            doc.metadata.insert(
                "references".into(),
                serde_json::to_string(&references).unwrap_or_default(),
            );
        }

        // Prefer plain-text bodies; index HTML bodies too (the viewer renders
        // them sandboxed; the chunker strips nothing — matches are against
        // the raw part text).
        for i in 0..msg.text_body_count() {
            if let Some(body) = msg.body_text(i) {
                push_body(&mut doc, &body, "text/plain");
            }
        }
        // Index HTML bodies only when no plain-text alternative exists —
        // mail-parser synthesizes an HTML body for text/plain parts and
        // multipart/alternative would otherwise be indexed twice. The raw
        // markup is stripped first so tags don't pollute the index.
        if msg.text_body_count() == 0 {
            for i in 0..msg.html_body_count() {
                if let Some(body) = msg.body_html(i) {
                    push_body(&mut doc, &crate::remote::html_to_text(&body), "text/html");
                }
            }
        }

        for att in msg.attachments() {
            let mime = att
                .content_type()
                .map(|ct| {
                    let sub = ct
                        .c_subtype
                        .as_ref()
                        .map(|s| s.as_ref())
                        .unwrap_or("octet-stream");
                    format!("{}/{sub}", ct.c_type)
                })
                .unwrap_or_else(|| "application/octet-stream".into());
            doc.attachments.push(AttachmentRef {
                filename: att.attachment_name().unwrap_or("unnamed").to_string(),
                mime,
                size: att.contents().len(),
                bytes: att.contents().to_vec(),
            });
        }
        Ok(doc)
    }
}

/// All text pieces of a header value (folded headers arrive as one
/// piece; repeated headers as a list). Empty when the header is absent.
fn header_texts(hv: &mail_parser::HeaderValue<'_>) -> Vec<String> {
    if let Some(list) = hv.as_text_list() {
        return list.iter().map(|c| c.to_string()).collect();
    }
    hv.as_text()
        .map(|t| vec![t.to_string()])
        .unwrap_or_default()
}

/// Normalize one msg-id token: strip a single pair of angle brackets
/// and surrounding whitespace/punctuation. Never fails — a malformed
/// token degrades to its trimmed raw text (empty tokens drop out).
fn clean_msg_id(tok: &str) -> String {
    let t = tok.trim().trim_end_matches([',', ';']).trim();
    let t = t
        .strip_prefix('<')
        .and_then(|s| s.strip_suffix('>'))
        .unwrap_or(t)
        .trim();
    t.to_string()
}

/// Ordered msg-id list from header text pieces (References ancestry is
/// oldest-first per RFC 5322 — order is preserved, not sorted).
fn msg_id_list(texts: &[String]) -> Vec<String> {
    texts
        .iter()
        .flat_map(|t| t.split_whitespace())
        .map(clean_msg_id)
        .filter(|t| !t.is_empty())
        .collect()
}

/// `Message-ID` is single-valued; take the first well-formed token so a
/// malformed multi-id header can't poison the key.
fn first_msg_id(raw: &str) -> Option<String> {
    raw.split_whitespace()
        .map(clean_msg_id)
        .find(|t| !t.is_empty())
}

fn push_body(doc: &mut ParsedDocument, body: &str, kind: &str) {
    if body.trim().is_empty() {
        return;
    }
    doc.metadata
        .insert(format!("body_{}", doc.blocks.len()), kind.into());
    doc.blocks.push(TextBlock {
        page: 0,
        bbox: None,
        line_range: None,
        text: body.to_string(),
        embed_text: None,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const EML: &[u8] = b"From: Alice <alice@example.com>\r\n\
To: bob@example.com\r\n\
Subject: Quarterly Report\r\n\
Date: Mon, 1 Jan 2024 10:00:00 +0000\r\n\
MIME-Version: 1.0\r\n\
Content-Type: text/plain; charset=utf-8\r\n\
\r\n\
Hello Bob,\r\n\
\r\n\
the quarterly numbers are attached.\r\n\
\r\n\
Alice\r\n";

    #[test]
    fn parses_headers_and_body() {
        let p = EmailParser;
        let doc = p.parse(&PathBuf::from("/m.eml"), EML).unwrap();
        assert_eq!(doc.doc_type, DocType::Email);
        assert_eq!(doc.metadata["subject"], "Quarterly Report");
        assert!(doc.metadata["from"].contains("alice@example.com"));
        assert_eq!(doc.metadata["to"], "bob@example.com");
        assert!(doc.metadata["date"].parse::<i64>().is_ok());
        assert_eq!(doc.blocks.len(), 1);
        assert!(doc.blocks[0].text.contains("quarterly numbers"));
    }

    #[test]
    fn parses_attachments() {
        let raw = b"From: a@x\r\nTo: b@y\r\nSubject: s\r\nMIME-Version: 1.0\r\n\
Content-Type: multipart/mixed; boundary=\"BB\"\r\n\r\n\
--BB\r\nContent-Type: text/plain\r\n\r\nbody text\r\n\
--BB\r\nContent-Type: application/pdf; name=\"rep.pdf\"\r\n\
Content-Disposition: attachment; filename=\"rep.pdf\"\r\n\
Content-Transfer-Encoding: base64\r\n\r\n\
JVBERi0xLjQ=\r\n--BB--\r\n";
        let p = EmailParser;
        let doc = p.parse(&PathBuf::from("/m.eml"), raw).unwrap();
        assert_eq!(doc.attachments.len(), 1);
        assert_eq!(doc.attachments[0].filename, "rep.pdf");
        assert_eq!(doc.attachments[0].mime, "application/pdf");
        assert!(doc.blocks.iter().any(|b| b.text.contains("body text")));
    }

    #[test]
    fn html_only_mail_is_indexed() {
        let raw = b"From: a@x\r\nSubject: h\r\nMIME-Version: 1.0\r\n\
Content-Type: text/html; charset=utf-8\r\n\r\n\
<html><body><p>only html here</p></body></html>\r\n";
        let doc = EmailParser.parse(&PathBuf::from("/m.eml"), raw).unwrap();
        assert_eq!(doc.blocks.len(), 1);
        assert!(doc.blocks[0].text.contains("only html here"));
        assert!(doc.metadata.contains_key("body_0"));
    }

    #[test]
    fn threading_headers_extracted() {
        let raw = b"From: a@x\r\nSubject: re: hi\r\n\
Message-ID: <m3@host>\r\n\
In-Reply-To: <m2@host>\r\n\
References: <m0@host> <m1@host>\r\n\r\nbody\r\n";
        let doc = EmailParser.parse(&PathBuf::from("/t.eml"), raw).unwrap();
        assert_eq!(doc.metadata["message_id"], "m3@host");
        assert_eq!(
            doc.metadata["in_reply_to"],
            serde_json::to_string(&["m2@host"]).unwrap()
        );
        assert_eq!(
            doc.metadata["references"],
            serde_json::to_string(&["m0@host", "m1@host"]).unwrap()
        );
    }

    #[test]
    fn threading_headers_missing() {
        let doc = EmailParser.parse(&PathBuf::from("/m.eml"), EML).unwrap();
        assert!(!doc.metadata.contains_key("message_id"));
        assert!(!doc.metadata.contains_key("in_reply_to"));
        assert!(!doc.metadata.contains_key("references"));
    }

    #[test]
    fn malformed_threading_headers_never_fail() {
        // no brackets, stray punctuation, empty-ish values — must parse
        let raw = b"From: a@x\r\n\
Message-ID:   not-an-id-with-brackets  \r\n\
In-Reply-To:\r\n\
References: <a@x>, <b@x>;;; <> <> <c@x\r\n\r\nbody\r\n";
        let doc = EmailParser.parse(&PathBuf::from("/t.eml"), raw).unwrap();
        assert_eq!(doc.metadata["message_id"], "not-an-id-with-brackets");
        assert!(!doc.metadata.contains_key("in_reply_to"));
        let refs: Vec<String> = serde_json::from_str(&doc.metadata["references"]).unwrap();
        // mail-parser may drop the unterminated `<c@x` token entirely —
        // either way the well-formed ids survive in order and nothing
        // empty leaks through
        assert_eq!(&refs[..2], ["a@x", "b@x"]);
        assert!(refs.iter().all(|r| !r.is_empty()));
    }

    #[test]
    fn threading_headers_multipart_alternative() {
        let raw = b"From: a@x\r\nSubject: s\r\n\
Message-ID: <m@h>\r\n\
MIME-Version: 1.0\r\n\
Content-Type: multipart/alternative; boundary=\"AB\"\r\n\r\n\
--AB\r\nContent-Type: text/plain; charset=utf-8\r\n\r\nplain body\r\n\
--AB\r\nContent-Type: text/html; charset=utf-8\r\n\r\n\
<html><body>html body</body></html>\r\n--AB--\r\n";
        let doc = EmailParser.parse(&PathBuf::from("/t.eml"), raw).unwrap();
        assert_eq!(doc.metadata["message_id"], "m@h");
        assert!(doc.blocks.iter().any(|b| b.text.contains("plain body")));
    }

    #[test]
    fn invalid_input_errors() {
        let p = EmailParser;
        let r = p.parse(&PathBuf::from("/x.eml"), &[0xff, 0xfe, 0xfd]);
        // mail-parser is lenient; either an error or empty doc is acceptable,
        // but it must not panic
        let _ = r;
    }
}
