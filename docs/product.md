# Search, Identify, and Verify in practice

At an office entrance, use **Identify** against the site’s enrollment gallery when the visitor has yet to claim an identity. Use **Verify** against one specific profile when a badge or an authenticated session has already established the claimed identity. **Search** is for authorized operators who need to review similar profiles. Verify uses the identity established by the badge or session, independently of the Search results.

| Question | Search · candidate retrieval | Identify · identity suggestion | Verify · 1:1 comparison |
| --- | --- | --- | --- |
| Is there a claimed identity? | No | No | One identity is claimed |
| Scope | 1:N within the authorized gallery | 1:N within the site's gallery | 1:1 against a single profile, potentially with multiple reference samples |
| Outcome | Zero to three distinct people for review | One suggestion, unknown, or recapture | Match, no match, or recapture |
| What if A and B have similar scores? | An authorized operator can see both | Withhold a suggestion if the gap is too small | Evaluate the claimed profile only |
| What should be measured? | Recall@3 and incorrect candidates returned for people outside the gallery | FNIR at the chosen FPIR and the misidentification rate | FNMR at the chosen FMR, by reference source |
| Who sees the result? | An operator with search permission | The operator. A public-facing device displays status only. | The requesting session, with no disclosure of other profiles |

The webcam pilot supports all three modes with consenting participants and operator review. The optional [live display](ui.md#live-camera-overlays) can label multiple participants in the demonstration. Each manual decision still requires just one person in view. The design uses the GPU for model inference and exact similarity scoring. The CPU handles ordinary application work, and model inference has no CPU fallback.

## 1. Reception desks and office entrances

[NIST Paperless Travel](https://pages.nist.gov/frvt/html/frvt_paperless_travel.html) reports separate tests with expected-present populations of 420 and 42,000 people and compares miss rates at an FPIR of 0.0003. In the [2021 simulation](https://www.nist.gov/news-events/news/2021/07/nist-evaluates-face-recognition-softwares-accuracy-flight-boarding), the best algorithm missed no passengers on 428 of 567 simulated boardings when one reference image was available per passenger. A flight-level measure illustrates how often staff may need to intervene even when the error rate for individual transactions is low. The data come from an aviation simulation, so office performance requires on-site evidence.

[Suprema FaceStation 2](https://docs.supremainc.com/en/device/facestation_2/authentication) documents configurable combinations of face, card, PIN, ID, and scheduling, along with optional duplicate checks at enrollment. Two reception flows follow from the distinction between identification and verification.

1. **The visitor has yet to present a badge or ID.** The participant steps into the capture area and starts a session at reception. The backend uses the capture device configuration to select active profiles for that site. If a second face appears, stop the session and ask the participant to stand alone in the capture area. Send a stable candidate only to an authorized display. If the result is ambiguous, offer a badge check or help from reception.
2. **The visitor presents a badge or has an authenticated session.** The backend resolves the authenticated session to a single identity and retrieves only that person's reference samples. A failed Verify ends in the verification flow. Visitors outside the enrollment gallery can use standard reception.

Each session ends after one decision or at expiry. Clear the result before the next person starts. Capture begins when a participant opts in. Passersby remain outside the capture flow, and enrolling a visitor requires a separate action. The webcam pilot can test the one-person workflow. Before proposing a fixed camera, measure changes in angle, walking speed, backlighting, eyeglasses, people standing behind the participant, and how many sessions require assistance per shift.

**Access decisions.** A similarity score conveys evidence about identity. If access control is integrated later, the business service must additionally validate the device, session freshness, site scope, current access rights, PAD requirements, and any additional factors. The pilot API has no door-control operation. Provide manual reception when connectivity fails, a device is unavailable, or the evidence is insufficient.

## 2. Verify and its role in eKYC

```mermaid
sequenceDiagram
    participant U as Participant
    participant A as Business application
    participant B as Backend and inference
    participant R as Reference source
    U->>A: Request verification for the current session
    A->>B: Send session token bound to identity and purpose
    B->>R: Retrieve the authorized reference for that identity
    R-->>B: Return sample, source type, and version
    U->>A: Capture a short clip following the prompt
    A->>B: Submit capture data bound to the session
    B->>B: Check capture quality, run PAD, and compare 1 to 1
    B-->>A: Return the match result and check outcomes
    A-->>U: Complete, request recapture, or offer assistance
```

This is the target workflow. The local pilot exercises profile selection and face comparison. Evaluate the three reference sources separately.

| Reference source | What the comparison can establish | Additional evidence or controls |
| --- | --- | --- |
| Photo added to the demo by an operator | Similarity to a manually labeled photo | The label still needs to be validated against the person. |
| Reference sample bound to a verified account at enrollment | The current capture is consistent with the enrolled person's reference | Bind the sample to the account, protect reference replacement, authenticate the session, and verify the capture source and PAD outcome. |
| Portrait from a validated identity document or an authorized identity source | Similarity between the captured face and the reference portrait | Verify the source, document validity, and relevant attributes through the business workflow. Measure document-to-selfie matching separately. |

For a deployed product, have the business service issue a short-lived, single-use token bound to the subject, purpose, device, reference source, and permitted attempts. Grant permission to replace a reference separately from permission to request Verify. The backend resolves the trusted reference for the claimed identity so the client supplies only the new capture. Recheck profile status before returning the result, and limit attempts per session and account. Keep other candidates’ names, reference photos, and raw scores out of the customer-facing response.

[NIST SP 800-63A-4](https://pages.nist.gov/800-63-4/sp800-63a.html) treats evidence validation and verification of the applicant's link to that evidence as separate steps. Face comparison addresses part of the latter. The product has yet to undergo an eKYC compliance assessment. [Verification research](research/verification.md), [Liveness and PAD research](research/liveness.md)

## 3. When the two nearest images belong to the same person

Consider one frame with gallery scores of A1 = 0.82, A2 = 0.81, A3 = 0.80, and B1 = 0.79. The numbers are illustrative.

- Retrieving only the top two images returns two samples of A. Deduplicating that result removes any opportunity to consider B. Counting A2 as a competing identity produces the wrong margin. Accepting the result because the deduplicated list contains one name can cause a false acceptance.
- **Search** aggregates samples by person before applying the result limit. With max aggregation, A scores 0.82 and B scores 0.79. **Identify** checks the 0.03 gap between those two people. An illustrative minimum margin of 0.05 would yield no identity suggestion even though the leading score is high.
- **Verify A** reads only A1–A3. The frame score is 0.82. The decision also depends on the other frames and the calibrated Verify threshold. Identify's 0.03 margin is unrelated to this verification decision.
- [Amazon Rekognition](https://docs.aws.amazon.com/rekognition/latest/dg/managing-face-collections.html) lets applications associate multiple face vectors with a user vector. This is one option for representing people. The internal aggregation formula is unspecified in the API.

[Person-level ranking research](research/identity-ranking.md), [Open-set decision research](research/open-set.md)

## 4. Before testing outside the lab

- Set separate permissions for gallery administration, operator Search, Identify devices, and services that call Verify. Scope the gallery by organization, site, and purpose before scoring. Reusing office enrollment data for eKYC requires a separate decision about whether that use is authorized.
- Give participants notice, obtain consent for pilot participation, and provide ways to withdraw, request deletion, and use an alternative process. Review how employee data is handled and keep access logs under restricted access. For deployment in Vietnam, review how the applicable provisions fit the use case. [Law 91/2025/QH15](https://vanban.chinhphu.vn/?classid=1&docid=214590&pageid=27160&typegroupid=3), [Biometric data provisions](https://xaydungchinhsach.chinhphu.vn/quy-dinh-bao-ve-du-lieu-ca-nhan-doi-voi-du-lieu-vi-tri-ca-nhan-du-lieu-sinh-trac-hoc-119250730155653784.htm), [Employee data provisions](https://xaydungchinhsach.chinhphu.vn/doanh-nghiep-phai-xoa-du-lieu-ca-nhan-nguoi-lao-dong-khi-cham-dut-hop-dong-119250728094419409.htm), [Decree 356/2025/NĐ-CP](https://vanban.chinhphu.vn/?docid=216387&pageid=27160)
- Evaluate each mode independently on the intended devices and data. Monitor differences in performance, provide a way to handle complaints, and allow each mode to be disabled separately. Run the first trials in observation mode with volunteers, with no effect on access rights or real transactions.
