//! mbox splitting (R3.8) — an `.mbox` file is a *container* of RFC-822
//! messages separated by `From ` envelope lines at column 0, not a
//! single message. `mail-parser` treats input as ONE message, so
//! without splitting a concatenated mbox would index only its first
//! message (or garbage) — silent misindexing.
//!
//! [`split`] returns the raw byte range of every message (envelope
//! line excluded, `>From`-escaped content lines restored). Callers
//! ingest each message as its own document under `{file}#msg:{n}` —
//! the same deterministic-child pattern as `#att:` attachments.
//!
//! Detection is by extension at the pipeline layer; a file with no
//! `From ` separator lines is not an mbox and falls back to the
//! ordinary single-message parse (a renamed `.eml` still indexes
//! correctly rather than erroring).

/// One message inside an mbox: 1-based position + raw RFC-822 bytes
/// (headers + body, `>From` escapes already resolved).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MboxMessage {
    /// 1-based message number — becomes `{file}#msg:{index}`.
    pub index: usize,
    pub bytes: Vec<u8>,
}

/// Split mbox bytes into messages. Returns an empty vec when no
/// `From ` envelope line exists (caller falls back to single-doc
/// parsing).
pub fn split(bytes: &[u8]) -> Vec<MboxMessage> {
    // Envelope separator: a line starting with `From ` at column 0.
    // Message bodies escape literal `From ` lines as `>From `, so a
    // bare `From ` at line start is unambiguous.
    let mut starts: Vec<usize> = Vec::new(); // byte offset of each `From ` line
    let mut pos = 0usize;
    while pos < bytes.len() {
        let line_end = memchr_lf(bytes, pos);
        if bytes[pos..].starts_with(b"From ") {
            starts.push(pos);
        }
        if line_end == bytes.len() {
            break;
        }
        pos = line_end + 1;
    }
    if starts.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(starts.len());
    for (i, &start) in starts.iter().enumerate() {
        // message bytes begin after the envelope line's newline
        let body_start = memchr_lf(bytes, start).saturating_add(1).min(bytes.len());
        let body_end = starts.get(i + 1).copied().unwrap_or(bytes.len());
        let raw = &bytes[body_start..body_end];
        // a trailing `From ` line with no content is not a message
        if raw.iter().all(|b| b.is_ascii_whitespace()) {
            continue;
        }
        out.push(MboxMessage {
            index: i + 1,
            bytes: unescape_from_lines(raw),
        });
    }
    out
}

/// Index of the next `\n` at or after `pos`, or `bytes.len()`.
fn memchr_lf(bytes: &[u8], pos: usize) -> usize {
    bytes[pos..]
        .iter()
        .position(|&b| b == b'\n')
        .map(|p| pos + p)
        .unwrap_or(bytes.len())
}

/// mboxrd content escape: a stored line beginning `>From` represents
/// message text beginning `From` — restore it by removing ONE leading
/// `>`. Deeper escapes (`>>From`) keep their extra `>`: the outermost
/// layer is the only one this container added. Line endings are
/// preserved byte-for-byte.
fn unescape_from_lines(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    let mut pos = 0usize;
    while pos < raw.len() {
        let end = memchr_lf(raw, pos);
        let line = &raw[pos..end];
        // mboxrd: any line of `>`+ immediately followed by `From` was
        // escaped by ONE extra outer `>` — remove exactly that one, so
        // stored `>>From` restores original content `>From` (#74).
        let gt = line.iter().take_while(|&&c| c == b'>').count();
        if gt > 0 && line[gt..].starts_with(b"From") {
            out.extend_from_slice(&line[1..]);
        } else {
            out.extend_from_slice(line);
        }
        if end < raw.len() {
            out.push(b'\n');
            pos = end + 1;
        } else {
            pos = end;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(mid: &str, body: &str) -> String {
        format!(
            "From someone@example.com Sat Jan  1 00:00:00 2022\n\
             Message-ID: <{mid}>\n\
             From: A U Thor <a@x>\n\
             To: B <b@x>\n\
             Subject: {mid}\n\
             Date: Sat, 1 Jan 2022 00:00:00 +0000\n\
             \n\
             {body}\n"
        )
    }

    #[test]
    fn splits_multiple_messages() {
        let mbox = format!("{}{}", msg("m1", "first body"), msg("m2", "second body"));
        let msgs = split(mbox.as_bytes());
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].index, 1);
        assert_eq!(msgs[1].index, 2);
        assert!(msgs[0].bytes.starts_with(b"Message-ID: <m1>"));
        assert!(msgs[0].bytes.windows(10).any(|w| w == b"first body"));
        assert!(msgs[1].bytes.windows(11).any(|w| w == b"second body"));
        // envelope line must NOT leak into message bytes
        assert!(!msgs[0].bytes.starts_with(b"From someone"));
    }

    #[test]
    fn no_from_lines_is_not_mbox() {
        let eml = b"From: a@x\nSubject: hi\n\nbody\n";
        assert!(split(eml).is_empty());
        assert!(split(b"").is_empty());
    }

    #[test]
    fn unescapes_from_lines() {
        // content line "From now on" is stored escaped as ">From now on"
        let mbox = format!(
            "{}From someone@example.com Sat Jan  1 00:00:00 2022\n\
             From: a@x\n\n\
             >From now on we write differently\n\
             normal line\n",
            msg("<m1>", "start")
        );
        let msgs = split(mbox.as_bytes());
        assert_eq!(msgs.len(), 2);
        let text = String::from_utf8_lossy(&msgs[1].bytes);
        assert!(text.contains("From now on we write differently"));
        assert!(!text.contains(">From now on"));
    }

    #[test]
    fn unescapes_nested_from_lines() {
        // original content lines `From`, `>From`, `>>From` are stored
        // one escape layer deeper: `>From`, `>>From`, `>>>From` — each
        // must lose exactly its outermost `>` (#74)
        let mbox = format!(
            "{}From someone@example.com Sat Jan  1 00:00:00 2022\n\
             From: a@x\n\n\
             >From depth0\n\
             >>From depth1\n\
             >>>From depth2\n\
             >ordinary quote line\n",
            msg("<m1>", "start")
        );
        let msgs = split(mbox.as_bytes());
        let text = String::from_utf8_lossy(&msgs[1].bytes);
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines.contains(&"From depth0"), "{lines:?}");
        assert!(lines.contains(&">From depth1"), "{lines:?}");
        assert!(lines.contains(&">>From depth2"), "{lines:?}");
        // ordinary quoted lines not involving `From` are untouched
        assert!(lines.contains(&">ordinary quote line"), "{lines:?}");
    }

    #[test]
    fn blank_lines_and_crlf() {
        let mbox = b"From a@x Sat Jan  1 00:00:00 2022\r\nFrom: a@x\r\n\r\nbody one\r\n\r\nFrom b@x Sat Jan  1 00:01:00 2022\r\nFrom: b@x\r\n\r\nbody two\r\n";
        let msgs = split(mbox);
        assert_eq!(msgs.len(), 2);
        assert!(msgs[0].bytes.ends_with(b"body one\r\n\r\n"));
        assert!(msgs[1].bytes.ends_with(b"body two\r\n"));
    }

    #[test]
    fn single_message_mbox() {
        let mbox = msg("only", "lone body");
        let msgs = split(mbox.as_bytes());
        assert_eq!(msgs.len(), 1);
        assert!(msgs[0].bytes.windows(9).any(|w| w == b"lone body"));
    }
}
