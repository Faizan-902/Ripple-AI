# Submission checklist

Use the [README](../README.md) for installation and exact evaluation commands. The [walkthrough](demo.mp4) runs for 2 minutes 20 seconds and the [API screenshot](api.png) shows the available routes.

## Evidence for the two briefs

| Area | Verification |
|---|---|
| Ingestion | POST /upload validates PDF bytes and limits. Extraction reads columns, filters recurring margins and collapses overprinted captions. The original 14-page fixture yields 53 passages. |
| Retrieval | The local model embeds batches of 16. Normalized NumPy vectors persist per topic. The query uses up to four unique passages. [Chunk-size experiment](../reports/chunk-sizes.json) and [threshold calibration](../reports/calibration-current.json) document the trade-offs. |
| Grounding | POST /chat checks topic coverage, injection attempts and verbatim evidence. Direct paired definitions and shared evidence improve comparison answers. Open the source under an answer to inspect the highlighted passage. |
| Diagrams | GET /images/{topicId} lists the current document's figures. The [six records](../examples/diagrams/images.json) describe the supplied images. Build the illustrated copy for that demonstration. Each of the first six questions in the [illustrated evaluation](../reports/illustrated.json) selects a different matching supplement. |
| Interface | Browser checks covered a new session, upload, disabled chat before indexing, diagram library, inline pictures, source expansion, refusals, OCR retry and a 375-pixel viewport. |
| Evaluation | The [unaltered chapter](../reports/submission.json) and [illustrated copy](../reports/illustrated.json) have separate labels. The benchmark checks selected words, exact citations, decisions and figure IDs. Review complete answers and per-answer review flags as well. A keyword match alone cannot guarantee factual correctness. |

## Edge cases

| Scenario | Behavior |
|---|---|
| Renamed text file, oversized upload | Invalid signature returns 400. Files above 20 MB return 413 before extraction. |
| Scan or no readable text | The first request returns 422 without saving an index. The user may explicitly retry English OCR. Unreadable documents still fail. |
| Duplicate upload, restart | The same bytes and OCR mode reuse a topic. Vectors and metadata are read from disk. Re-upload once after an upgrade to regenerate older indexes. |
| Concurrent uploads | Index writes are serialized in the local server. Distinct inputs have separate IDs and folders. |
| Chat before upload | The UI disables chat. The chat endpoint returns 404 for absent, malformed or unknown chapter IDs. Malformed IDs on metadata GET routes return 400. |
| Empty, whitespace or 5,000-character question | Validation returns 422. The limit is 800 characters. |
| Unrelated or adversarial request | The cricket and instruction-override examples are rejected before generation with no image. The near-match speed-of-light case is refused after checking evidence. |
| Generic question or competing figures | The generic sound definition has no diagram. The scoring gate allows a single best match and rejects weak caption overlap. |
| Model outage | A timeout or connection failure returns 503 with the model name. |
| Language and follow-ups | Hindi and Kannada script get an English-only notice. Follow-ups may use a previous verified quote from the same document. There is no full transcript memory. |

## Interpretation

The instrument chart is a separate supplied file. For the original textbook, declining to identify instrument parts is appropriate even though the original test label expects them. The illustrated upload includes the evidence on page 18. The companion captions are human-written study material and are visible on the added pages. The runtime has no chapter-specific answer map or image routing.

The two evaluations share questions. These are development checks on one chapter, not independent measurements across subjects. The model can make mistakes and a verified quotation does not establish every generated claim. Keep the server on localhost.
