
import csv


def read_tickets(file_path: str) -> list[dict]:
   
    tickets = []
    with open(file_path, "r", encoding="utf-8", errors="ignore") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            clean = {
                k.strip().lower(): str(v).strip()
                for k, v in row.items()
                if k is not None
            }
            tickets.append(clean)
    return tickets