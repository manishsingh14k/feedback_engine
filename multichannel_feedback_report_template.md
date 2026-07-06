# Multi-Channel Feedback Engine — Report Template
**Your channel:** [Your Channel Name] | **Tracked competitors:** [Channel A, Channel B, Channel C, ...]
**Corpus:** [N videos, M comments, T transcripts] | **Date range:** [rolling 12 months, refreshed weekly]

*Rows below are illustrative placeholders showing the expected shape of output — populate with real data once the channel list and comment/transcript corpus are ingested.*

---

## Executive summary
- **Top signal for your next video:** [topic] — requested across [N] competitor channels with no strong existing coverage
- **Top competitor weakness to differentiate on:** [Channel X] scores [Y]% negative sentiment on [topic] due to [recurring complaint]
- **Niche-wide expectation to watch:** [issue] appears across [N] channels — likely an audience-expectation problem for the whole content category, not one creator

---

## Section A — Next-video content backlog (cross-channel informed)

| Rank | Topic | Signal source | Channels/videos supporting | Normalized score | Suggested angle |
|---|---|---|---|---|---|
| 1 | [Topic] | Competitor whitespace (no one covers this well) | [Channel A] ×2, [Channel B] ×1 | High | [Angle that fills the gap] |
| 2 | [Topic] | Own-channel unmet request + competitor demand | Your channel ×2, [Channel C] ×1 | High | [Angle] |
| 3 | [Topic] | Competitor covered poorly (differentiation play) | [Channel B] — [X]% negative sentiment | Medium | Cover the same topic, fix the specific complaint below |
| 4 | [Topic] | Own-channel recurring request only | Your channel ×3 | Medium | [Angle] |
| 5 | [Topic] | Emerging (recent-comment weighted, low total volume) | [Channel A] — last 30 days | Low-Medium | Early signal — monitor before committing |

---

## Section B — Competitor whitespace map

| Topic | Requested on | Currently covered by | Opportunity size | Notes |
|---|---|---|---|---|
| [Topic] | [Channel A, Channel C] | Nobody in the tracked set | Large | Clearest net-new opportunity |
| [Topic] | [Channel B] | [Channel B], but 2 years old and outdated per comments | Medium | Update-and-improve play |
| [Topic] | [Channel A] | Your channel, but under-promoted (audience seems unaware it exists) | Small | Re-package/re-promote existing content rather than create new |

---

## Section C — Per-competitor sentiment & pain-point benchmark

### [Channel A]
- **Praise ratio / critique ratio:** [X]% / [Y]%
- **Top recurring pain points:** 1) [issue] — appears in [N] videos 2) [issue] 3) [issue]
- **Differentiator vs. your channel:** [what they do better] / [what you already do better]

### [Channel B]
- **Praise ratio / critique ratio:** [X]% / [Y]%
- **Top recurring pain points:** 1) [issue] 2) [issue] 3) [issue]
- **Differentiator vs. your channel:** [notes]

*(Repeat per tracked competitor channel.)*

---

## Section D — Niche-wide persistent issues (channel-agnostic)

| Issue | Channels where it appears | Type | Implication for your channel |
|---|---|---|---|
| [e.g. pacing/delivery speed] | Your channel + [Channel A, Channel B] | Actionable critique | Audience-wide expectation — fixing this could be a genuine differentiator, not just a your-channel fix |
| [e.g. sponsorship fatigue] | [Channel A, Channel C] | Value disagreement | Consider transparent disclosure as a trust differentiator |
| [e.g. downplaying job-market difficulty] | Your channel + [Channel B] | Value disagreement | Addressing directly may reduce repeat criticism niche-wide |

---

## Section E — Cross-channel high-resonance & testimonial scan

| Channel | Comment theme | Why flagged | Applicability to your strategy |
|---|---|---|---|
| [Channel A] | [theme, e.g. a reframe of the video's core claim that resonated more than the video itself] | Outlier engagement (3x+ channel median) | Consider testing this reframe as a headline angle |
| [Channel B] | [testimonial-style outcome comment] | Testimonial-grade | Signals what kind of transformation story resonates in this niche broadly |

---

## Section F — Content opportunity matrix

|  | **High coverage** | **Low/no coverage** |
|---|---|---|
| **High demand** | *Differentiate:* [topic] — covered but poorly received, room to do it better | *Priority:* [topic] — clear whitespace, build this next |
| **Low demand** | *Avoid:* [topic] — saturated, low audience interest | *Deprioritize:* [topic] — no signal either way, low urgency |

---

## Appendix — Methodology & refresh cadence
- **Data sources:** YouTube Data API (comments, metadata), caption tracks with ASR fallback (transcripts)
- **Classification taxonomy version:** [vX.X — track changes over time so topic comparisons stay consistent]
- **Normalization:** per-video median like-normalization, channel-size weighting, recency decay (recent uploads weighted higher)
- **Refresh schedule:** new uploads ingested weekly; full cross-channel re-aggregation monthly; persistent-issue tracker versioned to show whether known pain points are improving or worsening over time
