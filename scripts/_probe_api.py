"""Quick API probe to understand Polymarket endpoint structures."""
import asyncio
import json
import httpx

async def probe():
    async with httpx.AsyncClient(timeout=15) as c:
        # Get active markets with volume
        r = await c.get(
            "https://gamma-api.polymarket.com/markets",
            params={"active": "true", "closed": "false", "limit": 50}
        )
        data = r.json()
        active = [
            m for m in data
            if float(m.get("volumeNum", 0) or 0) > 10000
            and float(m.get("lastTradePrice", 0) or 0) > 0
        ]
        print(f"Markets with volume+price: {len(active)}")
        if not active:
            # Show all markets briefly
            for mm in data[:3]:
                print("  market:", mm.get("question", "?")[:50],
                      "vol:", mm.get("volumeNum"), "price:", mm.get("lastTradePrice"))
            return

        m = active[0]
        tids = json.loads(m.get("clobTokenIds", "[]"))
        print(f"Market: {m['question'][:60]}")
        print(f"Vol: ${float(m.get('volumeNum', 0)):,.0f}  Price: {m.get('lastTradePrice')}")
        print(f"Token IDs: {tids}")

        for tid in tids[:1]:
            print(f"\nTrying CLOB /book token={tid[:30]}...")
            rb = await c.get("https://clob.polymarket.com/book", params={"token_id": tid})
            print(f"  /book status: {rb.status_code}")
            if rb.status_code == 200:
                print(f"  book: {str(rb.json())[:300]}")

            rm = await c.get("https://clob.polymarket.com/midpoint", params={"token_id": tid})
            print(f"  /midpoint status: {rm.status_code}: {rm.text[:100]}")

            rs = await c.get("https://clob.polymarket.com/spread", params={"token_id": tid})
            print(f"  /spread status: {rs.status_code}: {rs.text[:100]}")

            # Price history with token_id
            import time
            rh = await c.get(
                "https://clob.polymarket.com/prices-history",
                params={"market": tid, "startTs": int(time.time()) - 86400 * 7,
                        "endTs": int(time.time()), "fidelity": 3600}
            )
            print(f"  /prices-history (token_id) status: {rh.status_code}: {rh.text[:200]}")

asyncio.run(probe())
