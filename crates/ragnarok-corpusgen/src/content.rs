//! Entity bank + paragraph templates for the synthetic corpus.
//!
//! Paragraphs are templates with `{slot}` placeholders filled from the
//! entity bank, so exact-term queries have unambiguous answers (a
//! generated invoice number appears in exactly the docs that mention
//! it) while semantic queries get meaningful distractors (topical
//! overlap across unrelated threads).

use rand::Rng;

#[derive(Debug, Clone, serde::Serialize)]
pub struct Person {
    pub id: String,
    pub name: String,
    pub email: String,
    /// "de" | "en" — drives template language choice.
    pub lang: &'static str,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Project {
    pub id: String,
    pub name: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Entities {
    pub persons: Vec<Person>,
    pub projects: Vec<Project>,
    pub invoices: Vec<String>,
    pub error_codes: Vec<String>,
}

/// Slots a paragraph template may reference.
#[derive(Debug, Clone, Copy)]
pub struct Slots<'a> {
    pub person: &'a Person,
    pub project: &'a Project,
    pub invoice: &'a str,
    pub error: &'a str,
    pub number: u32,
    pub day: u32,
    pub month: u32,
    pub weekday: &'a str,
}

const FIRST_DE: &[&str] = &[
    "Anna", "Ben", "Clara", "David", "Elena", "Felix", "Greta", "Hannes", "Ida", "Jonas", "Klara",
    "Lukas", "Miriam", "Noah", "Olivia", "Paul", "Rosa", "Simon", "Tara", "Viktor",
];
const LAST_DE: &[&str] = &[
    "Schmidt",
    "Müller",
    "Weber",
    "Fischer",
    "Wagner",
    "Becker",
    "Hoffmann",
    "Schulz",
    "Koch",
    "Richter",
    "Klein",
    "Wolf",
    "Schröder",
    "Neumann",
    "Schwarz",
];
const FIRST_EN: &[&str] = &[
    "Alice", "Bob", "Carol", "Dan", "Emma", "Frank", "Grace", "Henry", "Ivy", "Jack", "Kate",
    "Liam", "Mia", "Nick", "Olivia", "Pete", "Quinn", "Rachel", "Sam", "Tina",
];
const LAST_EN: &[&str] = &[
    "Smith", "Johnson", "Brown", "Taylor", "Miller", "Davis", "Wilson", "Anderson", "Thomas",
    "Jackson", "White", "Harris", "Martin", "Lee", "Walker",
];
const PROJECT_NAMES: &[&str] = &[
    "Project Falcon",
    "Project Aurora",
    "Kestrel migration",
    "Operation Lighthouse",
    "Apollo rollout",
    "Borealis",
    "Cobalt",
    "Delta initiative",
    "Echo platform",
    "Forge rewrite",
    "Granite",
    "Helios",
    "Iris",
    "Juniper",
    "Kite",
];
const INVOICE_PREFIXES: &[&str] = &["RE", "INV", "RG"];
const ERROR_CODES: &[&str] = &[
    "ERR-DB-1042",
    "ERR-DB-2077",
    "ERR-NET-3301",
    "ERR-AUTH-1180",
    "ERR-QUEUE-5520",
    "HTTP 502 Bad Gateway",
    "HTTP 504 Gateway Timeout",
    "TLS handshake failure",
    "ERR-IO-0917",
    "ERR-MEM-4410",
    "ERR-LOCK-6630",
    "ERR-PARSE-2205",
    "Fehlercode DB-7731",
    "Fehlercode NET-4412",
    "Fehlercode AUTH-0098",
];
const CITIES_DE: &[&str] = &[
    "München",
    "Berlin",
    "Hamburg",
    "Köln",
    "Frankfurt",
    "Stuttgart",
    "Düsseldorf",
    "Leipzig",
    "Dresden",
    "Hannover",
    "Nürnberg",
    "Essen",
    "Bremen",
    "Dortmund",
    "Wiesbaden",
    "Bonn",
];
const CITIES_EN: &[&str] = &[
    "Berlin",
    "Munich",
    "Hamburg",
    "Cologne",
    "Amsterdam",
    "Zurich",
    "Vienna",
    "Brussels",
    "Paris",
    "London",
    "Madrid",
    "Rome",
    "Lisbon",
    "Dublin",
    "Prague",
    "Warsaw",
];

const GREETINGS_DE: &[&str] = &[
    "Hallo {P},",
    "Guten Tag {P},",
    "Servus {P},",
    "Moin {P},",
    "Hallo zusammen,",
];
const GREETINGS_EN: &[&str] = &["Hi {P},", "Hello {P},", "Hey {P},", "Dear {P},", "Hi all,"];
const SIGNOFFS_DE: &[&str] = &[
    "Viele Grüße",
    "Beste Grüße",
    "Danke",
    "LG",
    "Mit freundlichen Grüßen",
];
const SIGNOFFS_EN: &[&str] = &[
    "Best regards,",
    "Thanks,",
    "Cheers,",
    "Best,",
    "Kind regards,",
];

/// Optional middle sentences — entity-free or `{P}` person-mentioning —
/// inserted between greeting and body. Extra combinatorial entropy for
/// the accidental-duplicate budget.
const FILLERS_DE: &[&str] = &[
    "Ich hoffe, es geht Ihnen gut.",
    "Kurze Nachfrage dazu.",
    "Vielen Dank im Voraus.",
    "Ich melde mich, sobald ich mehr weiß.",
    "Zur Info vorab.",
    "Entschuldigung für die späte Antwort.",
    "Ich habe {P} zur Info mit auf CC.",
    "{P} soll das bitte gegenzeichnen.",
    "Falls etwas unklar ist, melde ich mich gerne.",
    "Der aktuelle Stand ist im Wiki.",
];
const FILLERS_EN: &[&str] = &[
    "Hope you're doing well.",
    "Just a quick note.",
    "Sorry for the late reply.",
    "Following up on my earlier mail.",
    "Let me know your thoughts.",
    "Thanks in advance.",
    "Circling back on this.",
    "No rush on this one.",
    "Adding {P} to the loop.",
    "Looping in {P} for visibility.",
];

pub fn build_entities(rng: &mut impl Rng) -> Entities {
    let mut persons = Vec::new();
    for i in 0..FIRST_DE.len() {
        let first = FIRST_DE[i];
        let last = LAST_DE[i % LAST_DE.len()];
        persons.push(Person {
            id: format!("person:{first}-{last}"),
            name: format!("{first} {last}"),
            email: format!(
                "{}.{}@example.de",
                first.to_lowercase(),
                last.to_lowercase()
                    .replace('ö', "oe")
                    .replace('ü', "ue")
                    .replace('ä', "ae")
            ),
            lang: "de",
        });
    }
    for i in 0..FIRST_EN.len() {
        let first = FIRST_EN[i];
        let last = LAST_EN[i % LAST_EN.len()];
        persons.push(Person {
            id: format!("person:{first}-{last}"),
            name: format!("{first} {last}"),
            email: format!(
                "{}.{}@example.com",
                first.to_lowercase(),
                last.to_lowercase()
            ),
            lang: "en",
        });
    }
    // deterministic shuffle so ids don't correlate with list order
    for i in (1..persons.len()).rev() {
        let j = rng.gen_range(0..=i);
        persons.swap(i, j);
    }
    let projects = PROJECT_NAMES
        .iter()
        .enumerate()
        .map(|(i, n)| Project {
            id: format!("project:{i}"),
            name: n.to_string(),
        })
        .collect();
    let mut invoices: Vec<String> = INVOICE_PREFIXES
        .iter()
        .flat_map(|p| (1..=60).map(move |n| format!("{p}-2024-{n:04}")))
        .collect();
    for i in (1..invoices.len()).rev() {
        let j = rng.gen_range(0..=i);
        invoices.swap(i, j);
    }
    let mut error_codes: Vec<String> = ERROR_CODES.iter().map(|s| s.to_string()).collect();
    for i in (1..error_codes.len()).rev() {
        let j = rng.gen_range(0..=i);
        error_codes.swap(i, j);
    }
    Entities {
        persons,
        projects,
        invoices,
        error_codes,
    }
}

impl Entities {
    pub fn person(&self, i: usize) -> &Person {
        &self.persons[i % self.persons.len()]
    }
    pub fn project(&self, i: usize) -> &Project {
        &self.projects[i % self.projects.len()]
    }
    pub fn invoice(&self, i: usize) -> &str {
        &self.invoices[i % self.invoices.len()]
    }
    pub fn error(&self, i: usize) -> &str {
        &self.error_codes[i % self.error_codes.len()]
    }
}

/// (lang, topic, template). `{P}` person name, `{E}` email, `{PR}`
/// project, `{INV}` invoice, `{ERR}` error, `{N}` number, `{D}` day,
/// `{M}` month, `{WD}` weekday, `{CI}` city.
pub const TEMPLATES: &[(&str, &str, &str)] = &[
    // --- invoices / billing (EN) ---
    ("en", "invoice", "Invoice {INV} for {PR} is attached — the total comes to {N} EUR plus VAT."),
    ("en", "invoice", "Please find invoice {INV} in the shared folder; payment is due within 30 days."),
    ("en", "invoice", "The {PR} invoice {INV} was paid this morning, see the remittance advice."),
    ("en", "invoice", "Our accounting team flagged a mismatch on invoice {INV} — could you double-check the line items?"),
    ("en", "invoice", "Reminder: invoice {INV} from March is still outstanding. Let me know if anything is missing."),
    ("en", "invoice", "I have forwarded invoice {INV} to {P} for approval; expect a signature by Friday."),
    ("en", "invoice", "The corrected invoice {INV} supersedes the earlier one — the quantity field was wrong."),
    ("en", "invoice", "Can you resend invoice {INV}? It bounced back from the billing alias."),
    // --- invoices / billing (DE) ---
    ("de", "invoice", "Die Rechnung {INV} für {PR} liegt bei — der Gesamtbetrag beträgt {N} EUR zzgl. MwSt."),
    ("de", "invoice", "Bitte prüfen Sie Rechnung {INV}; die Zahlung ist innerhalb von 30 Tagen fällig."),
    ("de", "invoice", "Rechnung {INV} wurde heute Morgen überwiesen, siehe die Zahlungsbestätigung."),
    ("de", "invoice", "Unsere Buchhaltung hat eine Abweichung bei Rechnung {INV} gefunden — können Sie die Positionen prüfen?"),
    ("de", "invoice", "Zur Erinnerung: Rechnung {INV} vom März ist noch offen. Melden Sie sich, falls etwas fehlt."),
    ("de", "invoice", "Ich habe Rechnung {INV} an {P} zur Freigabe weitergeleitet; die Unterschrift kommt bis Freitag."),
    ("de", "invoice", "Die korrigierte Rechnung {INV} ersetzt die frühere — das Mengenfeld war falsch."),
    ("de", "invoice", "Können Sie Rechnung {INV} erneut senden? Sie ist am Buchhaltungs-Alias zurückgelaufen."),
    // --- ops / incidents (EN) ---
    ("en", "ops", "The nightly backup job failed again with {ERR}; logs are in /var/log/ragnarok/."),
    ("en", "ops", "We restarted the ingestion worker after the {ERR} alert cleared at {WD} {D}."),
    ("en", "ops", "Disk usage on the postgres host hit 87% — cleaned old WAL segments, now at 61%."),
    ("en", "ops", "The {PR} deploy went out at 02:00 UTC; smoke tests are green so far."),
    ("en", "ops", "Certificate for mail.example.com expires on the {D}.{M}. — renewal is already scheduled."),
    ("en", "ops", "Load average spiked to {N} during the reindex; it settled back to normal within ten minutes."),
    ("en", "ops", "I rolled back the {PR} config change — the canary showed elevated {ERR} rates."),
    ("en", "ops", "The new retention policy deleted {N} archived chunks; nothing user-visible changed."),
    ("en", "ops", "Postgres connection pool exhaustion caused the {ERR} burst; raised pool size to {N}."),
    ("en", "ops", "The qdrant optimizer finished its merge pass — segment count dropped from {N} to 4."),
    // --- ops / incidents (DE) ---
    ("de", "ops", "Der nächtliche Backup-Job ist wieder mit {ERR} fehlgeschlagen; Logs liegen unter /var/log/ragnarok/."),
    ("de", "ops", "Wir haben den Ingestion-Worker neu gestartet, nachdem der {ERR}-Alarm am {WD}, den {D}., zurückgesetzt wurde."),
    ("de", "ops", "Der Speicherplatz auf dem Postgres-Host lag bei 87 % — alte WAL-Segmente entfernt, jetzt bei 61 %."),
    ("de", "ops", "Das {PR}-Deployment ging um 02:00 UTC raus; die Smoke-Tests sind bisher grün."),
    ("de", "ops", "Das Zertifikat für mail.example.com läuft am {D}.{M}. ab — die Verlängerung ist bereits geplant."),
    ("de", "ops", "Die Last auf dem Reindex-Server stieg auf {N}; nach zehn Minuten war alles wieder normal."),
    ("de", "ops", "Ich habe die {PR}-Konfigurationsänderung zurückgerollt — der Canary zeigte erhöhte {ERR}-Raten."),
    ("de", "ops", "Die neue Aufbewahrungsrichtlinie hat {N} archivierte Chunks gelöscht; für Nutzer ändert sich nichts."),
    ("de", "ops", "Erschöpfte Postgres-Verbindungen verursachten den {ERR}-Ausbruch; Pool-Größe auf {N} erhöht."),
    ("de", "ops", "Der Qdrant-Optimizer hat seinen Merge-Lauf beendet — die Segmentzahl sank von {N} auf 4."),
    // --- project status (EN) ---
    ("en", "project", "{PR} is on track for the {D}.{M}. milestone; the remaining work is mostly documentation."),
    ("en", "project", "Quick update on {PR}: the migration script now handles {N} edge cases cleanly."),
    ("en", "project", "We decided to postpone the {PR} cutover to next sprint — {P} wants more soak time."),
    ("en", "project", "The {PR} retrospective notes are in the wiki; action items assigned to {P}."),
    ("en", "project", "{PR} budget review is {WD}; please bring your actuals, not estimates."),
    ("en", "project", "Good news: {PR} passed the external audit with only two minor findings."),
    ("en", "project", "I paired with {P} on the {PR} tokenizer issue — root cause was the BOM handling."),
    ("en", "project", "{PR} scope grew by roughly {N} story points after the requirements workshop."),
    // --- project status (DE) ---
    ("de", "project", "{PR} liegt im Plan für den Meilenstein am {D}.{M}.; offen ist vor allem die Dokumentation."),
    ("de", "project", "Kurzes Update zu {PR}: Das Migrationsskript behandelt jetzt {N} Sonderfälle sauber."),
    ("de", "project", "Wir verschieben den {PR}-Schnitt auf den nächsten Sprint — {P} möchte mehr Einweichzeit."),
    ("de", "project", "Die Retrospektive zu {PR} steht im Wiki; die Maßnahmen sind {P} zugewiesen."),
    ("de", "project", "Das {PR}-Budget-Review ist am {WD}; bitte bringen Sie die Ist-Zahlen mit, nicht die Planzahlen."),
    ("de", "project", "Gute Nachricht: {PR} hat das externe Audit mit nur zwei kleinen Feststellungen bestanden."),
    ("de", "project", "Ich habe mit {P} am {PR}-Tokenizer-Problem gepairt — die Ursache war der BOM-Umgang."),
    ("de", "project", "Der {PR}-Umfang ist nach dem Anforderungsworkshop um etwa {N} Story Points gewachsen."),
    // --- meetings / scheduling (EN) ---
    ("en", "meeting", "Can we move the {PR} sync to {WD} at 10:00? {P} has a conflict at the usual slot."),
    ("en", "meeting", "Agenda for Thursday: {PR} status, invoice {INV}, and the new hire onboarding."),
    ("en", "meeting", "The {CI} office visit is confirmed for the {D}.{M}. — hotel booking attached."),
    ("en", "meeting", "Reminder: design review for {PR} starts in 30 minutes, bring the mockups."),
    ("en", "meeting", "{P} asked me to find a slot for the vendor call — how does {WD} afternoon work?"),
    ("en", "meeting", "Minutes from yesterday's {PR} meeting are posted; decisions are in section 3."),
    // --- meetings / scheduling (DE) ---
    ("de", "meeting", "Können wir den {PR}-Sync auf {WD} um 10:00 Uhr verschieben? {P} hat einen Termin-Konflikt."),
    ("de", "meeting", "Agenda für Donnerstag: {PR}-Status, Rechnung {INV} und das Onboarding der neuen Kollegin."),
    ("de", "meeting", "Der Besuch im {CI}-Büro ist für den {D}.{M}. bestätigt — Hotelbuchung liegt anbei."),
    ("de", "meeting", "Erinnerung: Das Design-Review für {PR} beginnt in 30 Minuten, bitte Mockups mitbringen."),
    ("de", "meeting", "{P} hat mich gebeten, einen Termin für das Vendor-Gespräch zu finden — passt {WD}-Nachmittag?"),
    ("de", "meeting", "Das Protokoll des gestrigen {PR}-Meetings liegt vor; die Entscheidungen stehen in Abschnitt 3."),
    // --- support / misc (EN) ---
    ("en", "support", "Your ticket #4{N}21 has been escalated to tier 2; expect an update within 24 hours."),
    ("en", "support", "The password reset for your account completed — you can log in with the temporary code."),
    ("en", "support", "We shipped a fix for the search issue you reported; it will roll out tonight."),
    ("en", "support", "Thank you for the detailed reproduction steps — they made the {ERR} bug trivial to find."),
    ("en", "support", "Your export request finished; the archive is available in the downloads section."),
    ("en", "support", "Heads-up: planned maintenance on {WD} 02:00–04:00 UTC may briefly interrupt sync."),
    // --- support / misc (DE) ---
    ("de", "support", "Ihr Ticket #4{N}21 wurde an die zweite Stufe eskaliert; mit einer Rückmeldung in 24 Stunden."),
    ("de", "support", "Der Passwort-Reset für Ihr Konto ist abgeschlossen — Sie können sich mit dem temporären Code anmelden."),
    ("de", "support", "Wir haben einen Fix für das von Ihnen gemeldete Suchproblem veröffentlicht; er geht heute Nacht live."),
    ("de", "support", "Danke für die ausführlichen Reproduktionsschritte — damit war der {ERR}-Fehler schnell gefunden."),
    ("de", "support", "Ihre Export-Anfrage ist fertig; das Archiv liegt im Download-Bereich bereit."),
    ("de", "support", "Hinweis: Geplante Wartung am {WD}, 02:00–04:00 Uhr UTC, kann die Synchronisation kurz unterbrechen."),
    // --- personal / newsletter-ish (EN) ---
    ("en", "personal", "Happy birthday! Hope you get to enjoy the {CI} weather this weekend."),
    ("en", "personal", "Are we still on for lunch {WD}? The new place near the office looks promising."),
    ("en", "personal", "Just back from vacation — the {CI} trip was wonderful, photos in the shared album."),
    ("en", "personal", "Thanks for the book recommendation — I finished it on the train and loved it."),
    ("en", "personal", "Running late by about {N} minutes, traffic on the ring road is brutal today."),
    // --- personal / newsletter-ish (DE) ---
    ("de", "personal", "Alles Gute zum Geburtstag! Hoffentlich genießt du das {CI}-Wetter am Wochenende."),
    ("de", "personal", "Steht das Mittagessen am {WD} noch? Das neue Lokal in der Nähe sieht vielversprechend aus."),
    ("de", "personal", "Gerade aus dem Urlaub zurück — die {CI}-Reise war wunderbar, Fotos im gemeinsamen Album."),
    ("de", "personal", "Danke für die Buchempfehlung — ich habe es in der Bahn zu Ende gelesen und fand es toll."),
    ("de", "personal", "Ich habe etwa {N} Minuten Verspätung, der Verkehr auf der Stadtautobahn ist heute furchtbar."),
];

const WEEKDAYS_DE: &[&str] = &["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag"];
const WEEKDAYS_EN: &[&str] = &["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"];

/// Fill a template's `{slot}` placeholders. Returns the rendered
/// paragraph plus the entity ids it mentions.
pub fn render_template(
    lang: &str,
    topic: &str,
    tpl: &str,
    entities: &Entities,
    rng: &mut impl Rng,
    day: u32,
    month: u32,
) -> (String, Vec<String>) {
    let _ = topic;
    let person = entities.person(rng.gen_range(0..entities.persons.len()));
    let project = entities.project(rng.gen_range(0..entities.projects.len()));
    let invoice = entities.invoice(rng.gen_range(0..entities.invoices.len()));
    let error = entities.error(rng.gen_range(0..entities.error_codes.len()));
    let number = rng.gen_range(2..5000);
    let (wd, city) = if lang == "de" {
        (
            WEEKDAYS_DE[rng.gen_range(0..WEEKDAYS_DE.len())],
            CITIES_DE[rng.gen_range(0..CITIES_DE.len())],
        )
    } else {
        (
            WEEKDAYS_EN[rng.gen_range(0..WEEKDAYS_EN.len())],
            CITIES_EN[rng.gen_range(0..CITIES_EN.len())],
        )
    };
    let slots = Slots {
        person,
        project,
        invoice,
        error,
        number,
        day,
        month,
        weekday: wd,
    };
    // only keep entities the template actually references
    let mut mentioned = Vec::new();
    if tpl.contains("{P}") || tpl.contains("{E}") {
        mentioned.push(person.id.clone());
    }
    if tpl.contains("{PR}") {
        mentioned.push(project.id.clone());
    }
    if tpl.contains("{INV}") {
        mentioned.push(format!("invoice:{invoice}"));
    }
    if tpl.contains("{ERR}") {
        mentioned.push(format!("error:{error}"));
    }
    let text = tpl
        .replace("{P}", &slots.person.name)
        .replace("{E}", &slots.person.email)
        .replace("{PR}", &slots.project.name)
        .replace("{INV}", slots.invoice)
        .replace("{ERR}", slots.error)
        .replace("{N}", &number.to_string())
        .replace("{D}", &day.to_string())
        .replace("{M}", &month.to_string())
        .replace("{WD}", slots.weekday)
        .replace("{CI}", city);
    (text, mentioned)
}

/// Wrap a rendered template paragraph with a probabilistic greeting
/// and/or sign-off — the combinatorial space (template × slots ×
/// greeting person × sign-off) is what keeps accidental text
/// duplication under 1 % (R0.3 acceptance).
pub fn decorate(
    rng: &mut impl Rng,
    entities: &Entities,
    lang: &str,
    text: String,
    mut mentioned: Vec<String>,
) -> (String, Vec<String>) {
    let mut out = String::new();
    let mut prefix_lines: Vec<String> = Vec::new();
    if rng.gen_bool(0.85) {
        let bank = if lang == "de" {
            GREETINGS_DE
        } else {
            GREETINGS_EN
        };
        let tpl = bank[rng.gen_range(0..bank.len())];
        let p = entities.person(rng.gen_range(0..entities.persons.len()));
        if tpl.contains("{P}") {
            prefix_lines
                .push(tpl.replace("{P}", p.name.split(' ').next().unwrap_or(p.name.as_str())));
            mentioned.push(p.id.clone());
        } else {
            prefix_lines.push(tpl.to_string());
        }
    }
    if rng.gen_bool(0.7) {
        let bank = if lang == "de" { FILLERS_DE } else { FILLERS_EN };
        let tpl = bank[rng.gen_range(0..bank.len())];
        if tpl.contains("{P}") {
            let p = entities.person(rng.gen_range(0..entities.persons.len()));
            prefix_lines
                .push(tpl.replace("{P}", p.name.split(' ').next().unwrap_or(p.name.as_str())));
            mentioned.push(p.id.clone());
        } else {
            prefix_lines.push(tpl.to_string());
        }
    }
    if !prefix_lines.is_empty() {
        out.push_str(&prefix_lines.join("\n"));
        out.push('\n');
    }
    out.push_str(&text);
    if rng.gen_bool(0.75) {
        let bank = if lang == "de" {
            SIGNOFFS_DE
        } else {
            SIGNOFFS_EN
        };
        let sign = bank[rng.gen_range(0..bank.len())];
        let p = entities.person(rng.gen_range(0..entities.persons.len()));
        out.push_str("\n\n");
        out.push_str(sign);
        out.push(' ');
        out.push_str(p.name.split(' ').next().unwrap_or(p.name.as_str()));
        mentioned.push(p.id.clone());
    }
    mentioned.sort();
    mentioned.dedup();
    (out, mentioned)
}

/// Pick `n` distinct templates for one language+topic mix.
pub fn pick_templates<'a>(rng: &mut impl Rng, lang: &str, n: usize) -> Vec<&'a str> {
    let mut pool: Vec<&'a str> = TEMPLATES
        .iter()
        .filter(|(l, _, _)| *l == lang)
        .map(|(_, _, t)| *t)
        .collect();
    // deterministic partial Fisher-Yates
    for i in 0..pool.len().min(n.max(pool.len())) {
        let j = rng.gen_range(i..pool.len());
        pool.swap(i, j);
    }
    pool.truncate(n);
    pool
}

pub fn random_lang(rng: &mut impl Rng) -> &'static str {
    if rng.gen_bool(0.6) {
        "de"
    } else {
        "en"
    }
}
