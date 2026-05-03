
import argparse
import csv
import os
import sys
import time


from reader   import read_tickets
from detector import detect_company, is_high_risk
from searcher import search_corpus
from agent    import run_agent

DEFAULT_INPUT  = os.path.join("..", "support_tickets", "support_tickets.csv")
SAMPLE_INPUT   = os.path.join("..", "support_tickets", "sample_support_tickets.csv")
OUTPUT_PATH    = os.path.join("..", "support_tickets", "output.csv")

OUTPUT_FIELDS  = [
    "issue", "subject", "company",
    "status", "product_area", "response", "justification", "request_type"
]

def process_ticket(ticket: dict) -> dict:
    company = detect_company(ticket)

    high_risk = is_high_risk(ticket)

    context = search_corpus(ticket, company)

    result = run_agent(ticket, company, context)

    if high_risk and result["status"] == "replied":
        result["status"]        = "escalated"
        result["justification"] = (
            "[Safety override] High-risk keywords detected. "
            + result.get("justification", "")
        )

    return result

def main():
    parser = argparse.ArgumentParser(description="Support triage agent")
    parser.add_argument("--input",  default=None, help="Path to input CSV")
    parser.add_argument("--sample", action="store_true",
                        help="Run on sample_support_tickets.csv")
    args = parser.parse_args()

    if args.sample:
        input_path = SAMPLE_INPUT
    elif args.input:
        input_path = args.input
    else:
        input_path = DEFAULT_INPUT

    if not os.path.isfile(input_path):
        print(f"[ERROR] Input file not found: {input_path}")
        sys.exit(1)

    tickets = read_tickets(input_path)
    print(f"[INFO] Loaded {len(tickets)} tickets from {input_path}")
    print(f"[INFO] Writing output to {OUTPUT_PATH}\n")

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as out_fh:
        writer = csv.DictWriter(out_fh, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()

        for idx, ticket in enumerate(tickets, start=1):
            issue_preview = str(ticket.get("issue", ""))[:60].replace("\n", " ")
            print(f"[{idx:>3}/{len(tickets)}] Processing: {issue_preview}...")

            try:
                result = process_ticket(ticket)
            except Exception as e:
                print(f"         !! Error: {e}")
                result = {
                    "status":       "escalated",
                    "product_area": "Unknown",
                    "response":     "Unable to process automatically. "
                                    "A human agent will assist you.",
                    "justification": f"Pipeline error: {str(e)[:100]}",
                    "request_type": "product_issue",
                }

            row = {
                "issue":         ticket.get("issue",   ""),
                "subject":       ticket.get("subject", ""),
                "company":       ticket.get("company", ""),
                "status":        result.get("status",       "escalated"),
                "product_area":  result.get("product_area", "Unknown"),
                "response":      result.get("response",     ""),
                "justification": result.get("justification",""),
                "request_type":  result.get("request_type", "product_issue"),
            }
            writer.writerow(row)
            out_fh.flush()

            print(f"         → status={row['status']}  "
                  f"type={row['request_type']}  "
                  f"area={row['product_area']}")

            time.sleep(8)

    print(f"\n[DONE] Output saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()