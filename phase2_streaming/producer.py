import asyncio, csv, json, os, random, datetime as dt
from azure.eventhub import EventData
from azure.eventhub.aio import EventHubProducerClient
from azure.eventhub.exceptions import EventHubError

SEED = 42
RATE = 10          # events per second (brief allows 5-20)
DURATION = 120     # seconds to run
CSV_PATH = "data/raw/consumer_electronics_sales_data.csv"

def load_rows():
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def make_event(i, row, rng, replay_start):
    ts = replay_start + dt.timedelta(seconds=i / RATE)
    return {
        "event_id": f"evt-{SEED}-{i:07d}",
        "product_id": row["ProductID"],
        "category": row["ProductCategory"],
        "event_type": rng.choices(["view", "cart", "purchase"], weights=[70, 20, 10])[0],
        "metric_value": round((int(row["CustomerSatisfaction"]) - 3) / 2, 2),
        "latency_ms": rng.randint(50, 800),
        "event_timestamp": ts.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
        "origin": "SIMULATED from Kaggle rows (not an original clickstream)",
        "replay_start": replay_start.isoformat(),
    }

async def send_with_retry(producer, events, retries=3):
    for attempt in range(1, retries + 1):
        try:
            batch = await producer.create_batch()
            for e in events:
                batch.add(EventData(json.dumps(e)))
            await producer.send_batch(batch)
            return True
        except (EventHubError, OSError, asyncio.TimeoutError) as ex:
            wait = 2 ** attempt
            print(f"send failed (attempt {attempt}): {ex}; retrying in {wait}s")
            await asyncio.sleep(wait)
    return False

async def main():
    rows = load_rows()
    rng = random.Random(SEED)
    replay_start = dt.datetime.now(dt.timezone.utc)
    print("replay_start:", replay_start.isoformat())
    producer = EventHubProducerClient.from_connection_string(
        os.environ["EVENTHUB_CONN_STR"], eventhub_name=os.environ["EVENTHUB_NAME"])
    sent = failed = i = 0
    async with producer:
        try:
            for _ in range(DURATION):
                events = [make_event(i + k, rows[(i + k) % len(rows)], rng, replay_start)
                          for k in range(RATE)]
                if await send_with_retry(producer, events):
                    sent += RATE
                else:
                    failed += RATE
                i += RATE
                await asyncio.sleep(1)
        except asyncio.CancelledError:
            print("Shutdown requested")
        finally:
            print(f"Done. sent={sent} failed={failed}")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
