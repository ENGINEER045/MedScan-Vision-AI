# MedScan Pro evaluation worksheet

Record each run before using it in a presentation. Keep the final test set untouched until all model and threshold choices are fixed.

| Field | Your result |
| --- | --- |
| Run date, code revision and hardware | |
| Labels and definitions | |
| Independent physical packs and images per label | |
| Training, validation and test pack IDs | |
| Devices, backgrounds and lighting | |
| Validation macro F1 by architecture | |
| Chosen threshold, rationale and epoch | |
| Test accuracy and macro F1 | |
| Most confused pair and possible explanation | |
| Unseen product count and false matches | |
| Correct matches after OCR gate | |
| Known packages sent for manual review | |
| Median end-to-end scan time on target device | |

Use physically different packs and sessions, including different phones if possible. Do not give images of the same box new IDs. Include difficult cases such as glare, partial labels, near-identical strengths, another language and products outside the training vocabulary. Record the number of trials with each metric. Report classification accuracy separately from text verification and unknown rejection.

A useful viva explanation is that the CNN compares appearance, OCR checks whether printed text supports the same label, and the system can abstain when the evidence is weak. A copied package can pass both checks. Authoritative verification needs a separate trusted source.
