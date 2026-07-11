"""
generate_supplement.py - Adds diverse-topic examples to reduce the
model's reliance on "political Reuters style = Real" as a shortcut.

The original dataset is ~100% political news from 2016-2017. This adds
real and fake examples across tech, business, sports, health, and
entertainment, written in plain modern headline style (not Reuters
wire format), so the model learns actual credibility signals instead
of topic/formatting.
"""
import pandas as pd
import random

real_templates = [
    "{company} announces {product} with {feature} at {event}",
    "{company} reports quarterly earnings that beat analyst expectations",
    "Local {institution} approves new {policy} for next year",
    "{sport} team wins championship after {event_detail}",
    "Scientists at {institution} publish study on {topic} in peer-reviewed journal",
    "{city} city council votes to fund {project}",
    "Stock market closes {direction} amid {reason}",
    "{institution} researchers develop new method for {topic}",
    "Health officials recommend {action} following recent {topic} data",
    "{company} to open new office in {city}, creating {number} jobs",
]

fake_templates = [
    "SHOCKING: {celebrity} reveals secret that {authority} don't want you to know",
    "You won't believe what {celebrity} said about {topic}, {authority} FURIOUS",
    "Scientists CONFIRM {absurd_claim}, government has hidden this for decades",
    "BREAKING: {authority} caught admitting {absurd_claim} on hidden camera",
    "This one weird {topic} trick doctors HATE, big pharma silent",
    "Leaked documents PROVE {absurd_claim}, mainstream media refuses to report",
    "{celebrity} secretly {absurd_claim}, insiders reveal shocking truth",
    "Share before this gets DELETED: {authority} don't want you to see this",
    "Miracle {topic} cure discovered, {authority} trying to suppress it",
    "EXPOSED: {authority} have been lying about {topic} all along",
]

fill = {
    "company": ["Apple", "Samsung", "Microsoft", "Tesla", "Amazon", "Google", "Sony", "Intel"],
    "product": ["a new smartphone", "an updated laptop lineup", "a wearable device", "a software update"],
    "feature": ["improved battery life", "faster processing", "a redesigned interface", "better camera quality"],
    "event": ["its annual event", "a press conference", "a product launch", "a developer conference"],
    "institution": ["the local university", "a research hospital", "the state university", "a national laboratory"],
    "policy": ["curriculum", "budget plan", "zoning rule", "transportation plan"],
    "sport": ["the city's basketball", "the regional soccer", "the national baseball", "the local hockey"],
    "event_detail": ["a dramatic final match", "an undefeated season", "a last-minute comeback", "strong team performance"],
    "topic": ["nutrition", "sleep patterns", "renewable energy", "vaccine safety", "climate trends", "weight loss", "screen time"],
    "city": ["Springfield", "Riverside", "Franklin", "Georgetown", "Clinton", "Madison"],
    "project": ["road repairs", "a new park", "public transit upgrades", "a community center"],
    "direction": ["higher", "lower", "flat"],
    "reason": ["positive earnings reports", "interest rate news", "economic data", "trade developments"],
    "action": ["increased exercise", "regular checkups", "updated vaccination", "reduced screen time"],
    "number": ["200", "500", "1,000", "50"],
    "celebrity": ["a famous actor", "a well-known singer", "a popular influencer", "a TV host"],
    "authority": ["doctors", "the government", "scientists", "big pharma", "the media"],
    "absurd_claim": ["the moon landing was faked", "the earth is flat", "vaccines contain microchips",
                      "aliens control world governments", "5G towers cause illness", "the election was secretly rigged by robots"],
}

def fill_template(t):
    out = t
    for key, options in fill.items():
        while "{" + key + "}" in out:
            out = out.replace("{" + key + "}", random.choice(options), 1)
    return out

random.seed(42)
real_rows = [fill_template(random.choice(real_templates)) for _ in range(300)]
fake_rows = [fill_template(random.choice(fake_templates)) for _ in range(300)]

real_rows = list(dict.fromkeys(real_rows))  # dedupe, preserve order
fake_rows = list(dict.fromkeys(fake_rows))

print(f"Generated {len(real_rows)} unique real, {len(fake_rows)} unique fake supplemental examples")

pd.DataFrame({"title": real_rows, "text": real_rows, "subject": "diverse", "date": "2026"}).to_csv("supplement_real.csv", index=False)
pd.DataFrame({"title": fake_rows, "text": fake_rows, "subject": "diverse", "date": "2026"}).to_csv("supplement_fake.csv", index=False)
