import os
import json
import time
import logging
from collections import Counter, defaultdict
import requests
import gspread
from concurrent.futures import ThreadPoolExecutor, as_completed
from google.oauth2.service_account import Credentials


JOTFORM_BASE_URL  = "https://pw.jotform.com/API"  # swap to api.jotform.com if non-enterprise
PAGE_SIZE         = 1000  # JotForm's hard max per request is 1000; loop below pages past that
THREAD_PAGE_SIZE  = 1000
REQUEST_DELAY     = 0.15
MAX_WORKERS       = 12    # concurrent submission-thread fetches; lower this if you hit 429s
# New columns are added after the original five, so existing references to A:E still work.
MIN_SAMPLES       = 3     # past examples needed before predicting a next approver
MIN_MATCH         = 0.9   # share of examples that must agree
HEADERS = [
    "Unique ID", "Submission Date", "Status", "Approval Status", "Date",
    "Pending/Expired On", "Pending/Expired Since", "Next Stage",
]

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]

# These are read from environment variables so the same code works locally
# and as a Cloud Function (set them as env vars / secrets in the deploy step).
JOTFORM_API_KEY   = os.environ.get("JOTFORM_API_KEY", "YOUR_JOTFORM_API_KEY")
JOTFORM_FORM_ID   = os.environ.get("JOTFORM_FORM_ID", "YOUR_FORM_ID")
GOOGLE_SHEET_ID   = os.environ.get("GOOGLE_SHEET_ID", "YOUR_GOOGLE_SHEET_ID")
GOOGLE_CREDS_FILE = os.environ.get("GOOGLE_CREDS_FILE", "service_account.json")
SHEET_NAME        = "Sheet3"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

_session = requests.Session()


# ─── JotForm API ─────────────────────────────────────────────────────────────

def jf_get(endpoint: str, params: dict = None) -> dict:
    url = f"{JOTFORM_BASE_URL}{endpoint}"
    p = {"apikey": JOTFORM_API_KEY}
    p.update(params or {})
    resp = _session.get(url, params=p, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    if data.get("responseCode") != 200:
        raise RuntimeError(f"JotForm error on {endpoint}: {data}")
    return data


def fetch_all_submissions(form_id: str) -> list[dict]:
    submissions, offset = [], 0
    while True:
        log.info("Fetching submissions offset=%d ...", offset)
        data = jf_get(
            f"/form/{form_id}/submissions",
            params={
                "limit": PAGE_SIZE,
                "offset": offset,
                "orderby": "created_at",
                "direction": "ASC",
                "addWorkflowStatus": 1,
            },
        )
        batch = data.get("content", [])
        submissions.extend(batch)
        total = data["resultSet"]["count"]
        offset += len(batch)
        if offset >= total or not batch:
            break
        time.sleep(REQUEST_DELAY)
    log.info("Total submissions: %d", len(submissions))
    return submissions


def fetch_thread(submission_id: str) -> list[dict]:
    """The thread endpoint is paginated - page through it fully."""
    events, offset = [], 0
    while True:
        data = jf_get(
            f"/submission/{submission_id}/thread",
            params={"limit": THREAD_PAGE_SIZE, "offset": offset},
        )
        batch = data.get("content", [])
        events.extend(batch)
        result_set = data.get("resultSet", {})
        total = result_set.get("count", len(batch))
        offset += len(batch)
        if offset >= total or not batch:
            break
        time.sleep(REQUEST_DELAY)
    return events


# ─── Parsing ─────────────────────────────────────────────────────────────────

def get_answer(answers: dict, field_name: str) -> str:
    for v in answers.values():
        if v.get("name") == field_name:
            return str(v.get("answer", ""))
    return ""


def parse_unique_id(sub: dict) -> str:
    return get_answer(sub.get("answers", {}), "uniqueId") or sub.get("id", "")


def latest_workflow_instance_id(thread: list[dict]) -> str:
    """
    A submission can be edited and its workflow restarted (RESTART_EDIT),
    which creates a NEW workflowInstanceID but keeps reusing the same
    elementIDs (18, 19, ...) for the new run. If we don't filter to just the
    latest instance, an old run's stale/expired approval events get mixed in
    with the current run's and can overwrite the real status. We find the
    latest instance by taking the workflowInstanceID attached to the last
    event in the thread (thread is chronological).
    """
    for event in reversed(thread):
        wfid = event.get("actionDetails", {}).get("workflowInstanceID")
        if wfid:
            return wfid
    return ""


def filter_to_latest_instance(thread: list[dict]) -> list[dict]:
    latest = latest_workflow_instance_id(thread)
    if not latest:
        return thread
    return [e for e in thread if e.get("actionDetails", {}).get("workflowInstanceID") == latest]


def discover_approval_steps(thread: list[dict]) -> list[str]:
    """
    Finds every distinct Approval-widget elementID present in THIS submission's
    own thread (events whose actionDetails.title == 'Approval'), ordered by
    when each step first appears. Auto-discovering per submission avoids
    hardcoding elementIDs, which silently breaks the moment a submission's
    workflow branches differently or has a different number of approval
    steps than assumed.
    """
    first_seen: dict[str, str] = {}  # elementID -> earliest timestamp
    for event in thread:
        eid = str(event.get("elementID") or "")
        if not eid:
            continue
        details = event.get("actionDetails", {})
        if details.get("title") != "Approval":
            continue
        ts = event.get("timestamp", "")
        if eid not in first_seen or ts < first_seen[eid]:
            first_seen[eid] = ts
    return sorted(first_seen, key=lambda eid: first_seen[eid])


def _initial_recipients(events: list[dict]) -> str:
    """Originally-mailed address(es) for an approval step - handles both
    single-assignee (MAIL) and multi-assignee (MULTIPLE_APPROVAL_MAIL) steps."""
    for e in events:
        if e["actionType"] == "MAIL":
            details = e.get("actionDetails", {})
            if details.get("reason") == "START":
                return details.get("to", "")
        if e["actionType"] == "MULTIPLE_APPROVAL_MAIL":
            details = e.get("actionDetails", {})
            results = details.get("emailResults", [])
            if results:
                return ", ".join(r.get("email", "") for r in results if r.get("email"))
            raw = details.get("assigneeEmails")
            if raw:
                try:
                    return ", ".join(json.loads(raw).values())
                except Exception:
                    pass
    return ""


DECISION_ACTION_TYPES = {"APPROVE_REJECT", "MULTIPLE_APPROVE_REJECT", "EXPIRE"}


def parse_one_step(events: list[dict]) -> dict:
    """Returns {email, since, action_time, status} for a single approval step."""
    acting_email = _initial_recipients(events)
    # When the current assignee got it: step start, or the latest reassignment
    since = min((e.get("timestamp", "") for e in events if e.get("timestamp")), default="")

    for e in events:
        if e["actionType"] == "REASSIGN":
            acting_email = e.get("actionDetails", {}).get("newAssigneeEmail", acting_email)
            since = e.get("timestamp", since)

    action_time = ""
    status = "Pending"
    decided = False
    for e in events:
        if e["actionType"] in DECISION_ACTION_TYPES:
            details = e.get("actionDetails", {})
            action_time = e.get("timestamp", "")
            acting_email = details.get("assigneeEmail") or acting_email

            if e["actionType"] == "EXPIRE":
                status = "Expired"
                decided = True
                break

            outcome_type = details.get("type", "")
            if outcome_type == "APPROVE":
                status = "Approved"
            elif outcome_type == "REJECT":
                status = "Rejected"
            else:
                # Custom/non-standard outcome, or a multi-assignee step that
                # timed out (cancelReason: "EXPIRED"). Use JotForm's label.
                outcome_info = details.get("outcomeInfo", {}) or {}
                cancel_reason = details.get("cancelReason", "")
                status = (
                    details.get("text")
                    or outcome_info.get("text")
                    or outcome_type
                    or (cancel_reason.title() if cancel_reason else "")
                    or f"Unknown (id={details.get('id')})"
                )
            decided = True
            break

    if not decided:
        # No decision - check whether the step errored out (e.g. empty or
        # invalid approver email), which needs human attention.
        for e in events:
            if e["actionType"] == "FAIL":
                status = "Failed"
                action_time = e.get("timestamp", "")
                break

    return {"email": acting_email, "since": since, "action_time": action_time, "status": status}


def is_expired(status: str) -> bool:
    s = status.lower()
    return "expire" in s or "timeout" in s or "timed out" in s


def compute_walk_status(thread: list[dict]) -> dict:
    """
    Walks the latest workflow instance's approval steps in order.

    An expired step does NOT stop the walk if a later approval step exists
    (the workflow moved on to another approver).

    who / since describe the current pending approver, or the approver who let
    the last step expire. next_stage is "Approved" when every stage is
    finished, or why nobody is next; for pending items see predict_next().
    """
    thread = filter_to_latest_instance(thread)

    by_elem: dict[str, list[dict]] = {}
    for event in thread:
        eid = str(event.get("elementID") or "")
        by_elem.setdefault(eid, []).append(event)

    step_order = discover_approval_steps(thread)
    def result(status, next_stage, date="", who="", since="", current_step=""):
        return {"status": status, "date": date, "who": who, "since": since,
                "next_stage": next_stage, "current_step": current_step}

    if not step_order:
        return result("Pending", "")

    last_action_time = ""
    for i, eid in enumerate(step_order):
        step = parse_one_step(by_elem.get(eid, []))
        status = step["status"]

        if is_expired(status):
            if i + 1 < len(step_order):
                continue  # moved on to another approver
            return result(status, "No next approver", step["action_time"],
                          step["email"], step["action_time"])
        if status == "Pending":
            # next_stage is filled in later by predict_next()
            return result("Pending", "", who=step["email"], since=step["since"],
                          current_step=eid)
        if status != "Approved":
            # Rejected, Failed, or another custom outcome
            return result(status, status, step["action_time"])
        last_action_time = step["action_time"]

    return result("Approved", "Approved", last_action_time)


# ─── Next-approver prediction ────────────────────────────────────────────────

def email_answers(sub: dict) -> dict:
    """Form fields of a submission whose answer is a single email address."""
    found = {}
    for v in sub.get("answers", {}).values():
        value = str(v.get("answer", "")).strip().lower()
        if v.get("name") and "@" in value and " " not in value and "," not in value:
            found[v["name"]] = value
    return found


def learn_route(data: list[tuple]) -> tuple:
    """
    From all (submission, thread) pairs, learns:
      follows[step]  - which step came after it ("" = workflow ended approved)
      samples[step]  - (recipient, email fields) each time the step was sent
    """
    follows, samples = defaultdict(Counter), defaultdict(list)
    for sub, thread in data:
        latest = filter_to_latest_instance(thread)
        order = discover_approval_steps(latest)
        fields = email_answers(sub)
        for i, eid in enumerate(order):
            events = [e for e in latest if str(e.get("elementID") or "") == eid]
            recipient = _initial_recipients(events).strip().lower()
            if recipient:
                samples[eid].append((recipient, fields))
            if i + 1 < len(order):
                follows[eid][order[i + 1]] += 1
            elif parse_one_step(events)["status"] == "Approved":
                follows[eid][""] += 1
    return follows, samples


def predict_next(sub: dict, step: str, follows: dict, samples: dict) -> str:
    """
    Email of the approver after `step`, or "Approved" if `step` is the last one.
    Returns "Unknown" rather than guessing when past submissions are too few
    or disagree (e.g. the workflow branches).
    """
    seen = follows.get(step, Counter())
    total = sum(seen.values())
    if total < MIN_SAMPLES:
        return "Unknown"
    next_step, count = seen.most_common(1)[0]
    if count / total < MIN_MATCH:
        return "Unknown"
    if not next_step:
        return "Approved"

    history = samples.get(next_step, [])
    if len(history) < MIN_SAMPLES:
        return "Unknown"

    # 1) Is the recipient taken from a form field?
    matches = Counter(name for recipient, fields in history
                      for name, value in fields.items() if value == recipient)
    if matches:
        name, hits = matches.most_common(1)[0]
        if hits / len(history) >= MIN_MATCH:
            return email_answers(sub).get(name, "Unknown")

    # 2) Otherwise, is it always the same person?
    recipient, hits = Counter(r for r, _ in history).most_common(1)[0]
    return recipient if hits / len(history) >= MIN_MATCH else "Unknown"


def build_row(sub: dict, thread: list[dict], follows: dict, samples: dict) -> list:
    walk = compute_walk_status(thread)
    next_stage = walk["next_stage"]
    if walk["current_step"]:
        next_stage = predict_next(sub, walk["current_step"], follows, samples)
    # Date is filled only once the workflow is fully approved
    date = walk["date"] if walk["status"] == "Approved" else ""

    return [
        parse_unique_id(sub),
        sub.get("created_at", ""),
        sub.get("status", ""),  # e.g. ACTIVE
        walk["status"],
        date,
        walk["who"],
        walk["since"],
        next_stage,
    ]


def process_all_submissions(submissions: list[dict]) -> list[list]:
    data = []
    total = len(submissions)
    done = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(fetch_thread, sub.get("id", "")): sub for sub in submissions}
        for future in as_completed(futures):
            sub = futures[future]
            done += 1
            try:
                data.append((sub, future.result()))
            except Exception as exc:
                log.warning("  Skipped %s: %s", sub.get("id", ""), exc)
            if done % 25 == 0 or done == total:
                log.info("Processed %d/%d submissions ...", done, total)

    # Threads arrive in random order; keep the sheet sorted by submission date
    data.sort(key=lambda pair: pair[0].get("created_at", ""))

    # All threads are needed before the next approver can be predicted
    follows, samples = learn_route(data)
    return [build_row(sub, thread, follows, samples) for sub, thread in data]


# ─── Google Sheets helpers ────────────────────────────────────────────────────

def col_letter(n: int) -> str:
    """1 -> 'A', 2 -> 'B', 27 -> 'AA', etc."""
    letters = ""
    while n > 0:
        n, rem = divmod(n - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


def get_or_create_sheet(client: gspread.Client, spreadsheet_id: str) -> gspread.Worksheet:
    ss = client.open_by_key(spreadsheet_id)
    try:
        ws = ss.worksheet(SHEET_NAME)
        log.info("Found existing sheet: '%s'", SHEET_NAME)
    except gspread.WorksheetNotFound:
        ws = ss.add_worksheet(title=SHEET_NAME, rows=5000, cols=len(HEADERS))
        log.info("Created new sheet: '%s'", SHEET_NAME)
    # An existing tab may be too narrow for the new columns
    if ws.col_count < len(HEADERS):
        ws.add_cols(len(HEADERS) - ws.col_count)
    return ws


def setup_headers(ws: gspread.Worksheet):
    if ws.row_values(1) == HEADERS:
        return
    ws.update(range_name="A1", values=[HEADERS])
    sheet_id = ws.id
    ws.spreadsheet.batch_update({"requests": [
        {
            "repeatCell": {
                "range": {
                    "sheetId": sheet_id,
                    "startRowIndex": 0, "endRowIndex": 1,
                    "startColumnIndex": 0, "endColumnIndex": len(HEADERS),
                },
                "cell": {
                    "userEnteredFormat": {
                        "backgroundColor": {"red": 0.122, "green": 0.306, "blue": 0.475},
                        "textFormat": {
                            "bold": True,
                            "foregroundColor": {"red": 1, "green": 1, "blue": 1},
                            "fontSize": 10,
                        },
                        "horizontalAlignment": "CENTER",
                    }
                },
                "fields": "userEnteredFormat(backgroundColor,textFormat,horizontalAlignment)",
            }
        },
        {
            "updateSheetProperties": {
                "properties": {
                    "sheetId": sheet_id,
                    "gridProperties": {"frozenRowCount": 1},
                },
                "fields": "gridProperties.frozenRowCount",
            }
        },
    ]})
    log.info("Headers written and formatted.")


def setup_conditional_formatting(ws: gspread.Worksheet):
    """Traffic-light colours on the Approval Status column."""
    sheet_id = ws.id
    col = HEADERS.index("Approval Status")

    rules = []
    for val, r, g, b in [
        ("Approved", 0.714, 0.843, 0.659),
        ("Pending", 1.0, 0.878, 0.698),
        ("Rejected", 0.918, 0.600, 0.600),
        ("Failed", 0.6, 0.2, 0.2),
        ("Expired", 0.7, 0.7, 0.7),
    ]:
        rules.append({
            "addConditionalFormatRule": {
                "rule": {
                    "ranges": [{
                        "sheetId": sheet_id,
                        "startRowIndex": 1,
                        "startColumnIndex": col,
                        "endColumnIndex": col + 1,
                    }],
                    "booleanRule": {
                        "condition": {
                            "type": "TEXT_EQ",
                            "values": [{"userEnteredValue": val}],
                        },
                        "format": {"backgroundColor": {"red": r, "green": g, "blue": b}},
                    },
                },
                "index": 0,
            }
        })

    ws.spreadsheet.batch_update({"requests": rules})
    log.info("Conditional formatting applied.")


def clear_sheet_body(ws: gspread.Worksheet):
    """Wipes every row below the header, keeping the header and formatting."""
    total_rows = ws.row_count
    if total_rows > 1:
        last_col = col_letter(len(HEADERS))
        ws.batch_clear([f"A2:{last_col}{total_rows}"])
    log.info("Cleared existing data rows (kept header).")


def write_all_rows(ws: gspread.Worksheet, rows: list[list]):
    """
    Writes to an explicit A2:<last_col><last_row> range instead of
    ws.append_rows(), so stray values elsewhere on the sheet can't shift
    where the data lands.
    """
    if not rows:
        log.info("No rows to write.")
        return

    last_row = 1 + len(rows)  # header occupies row 1
    if ws.row_count < last_row:
        ws.add_rows(last_row - ws.row_count)
    last_col = col_letter(len(HEADERS))
    range_name = f"A2:{last_col}{last_row}"

    ws.update(range_name=range_name, values=rows, raw=False)  # raw=False == USER_ENTERED
    log.info("Wrote %d fresh rows to %s.", len(rows), range_name)


# ─── Core sync (shared by CLI + Cloud Function entry points) ─────────────────

def run_sync() -> dict:
    if JOTFORM_API_KEY == "YOUR_JOTFORM_API_KEY":
        raise RuntimeError("Set JOTFORM_API_KEY env var.")
    if JOTFORM_FORM_ID == "YOUR_FORM_ID":
        raise RuntimeError("Set JOTFORM_FORM_ID env var.")
    if GOOGLE_SHEET_ID == "YOUR_GOOGLE_SHEET_ID":
        raise RuntimeError("Set GOOGLE_SHEET_ID env var.")
    if not os.path.exists(GOOGLE_CREDS_FILE):
        raise RuntimeError(f"Creds file not found: {GOOGLE_CREDS_FILE}")

    log.info("Connecting to Google Sheets ...")
    creds = Credentials.from_service_account_file(GOOGLE_CREDS_FILE, scopes=SCOPES)
    client = gspread.authorize(creds)
    ws = get_or_create_sheet(client, GOOGLE_SHEET_ID)

    is_new = ws.row_values(1) != HEADERS
    setup_headers(ws)
    if is_new:
        setup_conditional_formatting(ws)

    submissions = fetch_all_submissions(JOTFORM_FORM_ID)
    log.info("Fetching threads for %d submissions with %d workers ...", len(submissions), MAX_WORKERS)
    all_rows = process_all_submissions(submissions)

    # Clear only after fetching succeeded, so a JotForm error leaves old data intact
    clear_sheet_body(ws)
    log.info("Writing %d rows ...", len(all_rows))
    write_all_rows(ws, all_rows)

    log.info("Done! Sheet: https://docs.google.com/spreadsheets/d/%s", GOOGLE_SHEET_ID)
    return {"status": "ok", "rows_written": len(all_rows)}


# ─── Cloud Function HTTP entry point ─────────────────────────────────────────
# Deploy with: gcloud functions deploy syncJotformToSheet --entry-point sync_http ...

def sync_http(request):
    """HTTP-triggered Cloud Function entry point (functions-framework compatible)."""
    try:
        result = run_sync()
        return (result, 200)
    except Exception as exc:
        log.exception("Sync failed")
        return ({"status": "error", "message": str(exc)}, 500)


# ─── CLI entry point ──────────────────────────────────────────────────────────

def main():
    result = run_sync()
    print(result)


if __name__ == "__main__":
    main()