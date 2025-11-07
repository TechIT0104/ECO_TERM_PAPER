import os
import re
from typing import Dict, Any, List
import requests
from dotenv import load_dotenv

BTC_ADDR_REGEX = r"\b([13][a-km-zA-HJ-NP-Z1-9]{25,34})\b"
BLOCKCYPHER_BASE = "https://api.blockcypher.com/v1/btc/main"

load_dotenv(override=False)


def extract_addresses(text: str) -> List[str]:
    if not text:
        return []
    return re.findall(BTC_ADDR_REGEX, text)


def get_address_info(address: str, token: str | None = None) -> Dict[str, Any]:
    params = {}
    if not token:
        token = os.getenv("BLOCKCYPHER_TOKEN")
    if token:
        params["token"] = token
    url = f"{BLOCKCYPHER_BASE}/addrs/{address}"
    try:
        r = requests.get(url, params=params, timeout=10)
        if r.status_code == 200:
            js = r.json()
            return {
                "address": address,
                "n_tx": js.get("n_tx"),
                "total_received": js.get("total_received"),
                "total_sent": js.get("total_sent"),
                "balance": js.get("balance"),
                "unconfirmed_balance": js.get("unconfirmed_balance"),
                "final_balance": js.get("final_balance"),
                "api": "blockcypher",
            }
        else:
            return {"address": address, "api": "blockcypher", "status": r.status_code, "error": r.text[:200]}
    except Exception as e:
        return {"address": address, "api": "blockcypher", "error": str(e)}


def enrich_row_with_blockchain(row: Dict[str, Any], token: str | None = None) -> Dict[str, Any]:
    # search addresses in combined text fields
    text = " ".join([str(row.get("Item", "")), str(row.get("ItemDescription", ""))])
    addrs = extract_addresses(text)
    infos = [get_address_info(a, token=token) for a in addrs[:5]]  # cap to 5 lookups per row
    return {"addresses": addrs, "address_info": infos}
