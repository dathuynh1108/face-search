# Demo interface

The main page has two tabs, **Camera search** and **Photo gallery**. The **+ Add photos** button stays at the top of the page before webcam permission is granted, when the gallery is empty, and before search thresholds are calibrated. Its accessible name is “Add photos.” The demo opens after the operator enters the local access code.

## Proposed layout

```text
Face Search                  Gallery · 28 profiles    [ + Add photos ]
Camera search    Photo gallery
[ Find candidates ]  [ Identify • ]  [ Verify 1:1 ]
───────────────────────────────────────────────────────────────────
┌───────────────────────────────────┐   Latest result
│                                   │   [Enrolled photo]  An · 42f2c531
│         Live video, 16:9          │   Possible match
│        One person in frame        │   3/3 frames agree
│                                   │   [View profile]  [Clear result]
└───────────────────────────────────┘
[ Start camera ]   [ Identify ]   [ Stop camera ]
```

The layout uses sample data. On narrow screens, place the result below the action buttons. Use text labels for every status, make keyboard focus visible, announce results through an `aria-live` region, and return focus to the button that opened a dialog when it closes.

## 1. Add photos to the gallery

1. Open **Add photos** from the header, the empty gallery, or a profile. Pause search, turn off the camera, and clear the previous result. Choose **Create a profile** or **Add to an existing profile**. When opened from a profile, preselect that person by ID.
2. Enter a display name for a new profile. For an existing person, search the list by name and confirm the profile photo and short ID. Different people can share the same name. Show the number of photos already enrolled and the number of slots available.
3. Select or drag and drop 1–5 JPEG or PNG files. Show a local thumbnail, size, status, and remove button for each file. Flag batches that exceed the available slots and flag unsupported or oversized files immediately. Upload begins only after the operator requests a check.
4. Explain the three pilot uses, candidate search, identification, and verification. Show which images will be stored, when they expire, and how to delete them. The operator confirms permission to use the participant's photos. When they select **Check photos**, send each image in sequence to `POST /photos/inspect`. Draw the face box on the EXIF-oriented preview using the normalized coordinates. Profile creation occurs at the save step.
5. Show errors next to the relevant files. For photos with multiple people, ask the operator to choose a photo with one person. Give specific guidance for blur, poor lighting, faces that are too small, or faces that are tilted. For duplicates, show “This photo is already in the gallery.” The operator removes or replaces failed photos and runs the check again.
6. Before saving, show the name, the ID if the profile already exists, and the existing and new photos together. Ask the operator to confirm “All selected photos show this person.” Enable **Save N photos** when at least one photo remains, every photo has passed the checks, and all confirmations are complete. Changing the person or photos, or withdrawing consent, invalidates the final confirmation. Recheck any replacement file.
7. Send a single batch to the [photo enrollment API](api.md). Disable the save button while the request is in progress. On success, close the dialog, refresh the profile, photo count, and gallery status, and show “Added N photos for …” with a **Camera search** action. On failure, keep the selection so the operator can correct it. If no response arrives, retry only with the same content and request key. On cancel, revoke object URLs, release file references, and ignore late responses.

**Acceptance example.** A batch contains two clear photos and one group photo. The operator sees two passed checks and “This photo contains multiple people.” At this point, no records have been saved. Removing the group photo, confirming, and choosing **Save 2 photos** creates one profile with two enrolled samples available to the next request.

## 2. Camera search

### Live camera overlays

**Live identification** is selected by default in Identify and Find candidates. The operator confirms permission from everyone in view before starting the camera. The client sends new JPEGs through the [live WebSocket](api.md#live-camera-websocket), with at most one request in flight. Identify updates automatically. In Find candidates, the operator can also select Search for a ranked shortlist from a one-person capture. Selecting Single capture disables streaming and restores manual operation.

RetinaFace supplies up to six boxes. The UI mirrors the horizontal coordinate as `1 - x - width`, scales each box to the displayed video and centers it within any letterboxing. The label text stays upright. A green box carries a possible match after three consecutive usable samples. A white box marks an unknown visitor. Amber labels explain quality failures. The side panel shows the current profiles. An expired reply cannot restore an old name. The browser clears each overlay 750 ms after its source frame was captured at the latest.

Verify uses **Live face boxes**. The preview runs only the detector, with no profile lookup. The operator selects an account and presses Verify for the separate one-to-one check. If the camera does not deliver video, the UI withholds capture controls. It releases the stream on a stall, a hidden tab, a mode change, navigation, sign-out or Stop camera. Live capture can continue while the view is active.

### Manual comparisons

Choose the mode before capturing frames. The operator demo defaults to **Identify** to simulate an office entrance. Restrict this administrative interface to operators.

| Mode | Action and result |
| --- | --- |
| **Find candidates** | Select **Search** to call `/search`. For `results`, show up to three ranked profiles for review. If the array is empty, show “No candidates found.” Present any returned profiles as candidates. |
| **Identify** | Select **Identify** to call `/identify`. Show at most one possible match, using the result states below. |
| **Verify 1:1** | Choose the target profile using its photo, name, and short ID, or open verification from the profile details. Show “Verifying against …” and keep the button disabled until a profile is selected. Select **Verify** to send `person_id` and the frames to `/verify`. Show “Face match” for `face_match` or “Face does not match” for `no_match`. Show “The operator added the reference photo. This check does not verify identity documents or liveness.” |

Changing the mode or target profile cancels any pending attempt, clears the previous data, and requires a fresh capture. Each mode reads its own status from `GET /gallery`. All modes share the following camera workflow.

- When the page opens, load only the gallery status. Once the user consents to the current use, they select **Start camera**. Call [getUserMedia](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia) with the user-facing camera, a preferred resolution of 1280×720, and `audio: false`. Serve the demo on localhost or HTTPS. The app does not ask for microphone permission.
- With **Single capture**, the preview shows the local video feed. CSS can mirror the preview while the uploaded frames retain their original orientation. Show “Each attempt sends 3 frames. Video is not saved.” If the gallery is empty or the selected mode is unavailable, explain why and disable that mode's action.
- Selecting the action clears the old result and captures three new frames at approximately 0, 250, and 500 ms. Check that media timestamps increase and wait up to 2 seconds for three distinct frames. Preserve the aspect ratio, cap the long edge at 1280 px, and start with JPEG quality 0.85. If there are too few frames, ask the user to capture again. Send one POST for the selected mode. Attempts are never queued or retried automatically.
- Manual capture allows one pending attempt. Show “Capturing frame 2 of 3,” followed by “Searching.” Time out the HTTP request after 5 seconds. Release captured frames from memory after processing. Between attempts, the camera provides a preview only. Stop it after 60 seconds of inactivity.
- When the user selects **Stop camera**, switches tabs, the page becomes hidden, the device disconnects, or the user signs out, cancel the request with `AbortController`, increment the internal session counter, [stop each track](https://developer.mozilla.org/en-US/docs/Web/API/MediaStreamTrack/stop), detach `srcObject`, and clear the result and buffered frames. Ignore results from earlier sessions. If the user closes the camera before permission is granted, stop any stream that arrives later. Clear the result after 15 seconds or immediately when the user selects **Clear result**.

| State | UI response |
| --- | --- |
| Permission denied, webcam busy, or device disconnected | Explain the specific cause and how to retry. **Add photos** remains available. |
| `empty` | Show “The gallery has no photos yet” and an **Add photos** button. |
| `retry` | Show guidance for the returned error code. Omit names. |
| `unknown` | Show “No match found” and allow another capture. Keep webcam images out of automatic enrollment. |
| `match` | Show “Possible match,” the name, short profile ID, enrolled photo, and number of agreeing frames. Show the cosine score only in the technical details and keep it in its original units. |
| `401`, `429`, `503`, or network error | Clear the previous suggestion and explain that the session expired, the service is busy, the service is unavailable, or the connection was lost, as appropriate. Let the user retry manually. |

## 3. Photo gallery and deletion

Paginate the gallery. Each row shows a profile photo, name, short ID, photo count, expiration date, and **Add photos** and **View profile** buttons. Use the first eight UUID characters for the short ID and show the complete ID in the profile details. Send the full UUID for every action. By default, use the oldest remaining valid photo as the profile photo.

In the profile details, the operator can select **Delete photo** or **Delete profile** after confirming the person's name and the number of photos to delete. If only one photo remains, offer deletion of the entire profile. A profile with five photos has no enrollment slots left. After a change, discard cached thumbnails, results, and the old gallery page, then fetch the latest data from the server. If the profile expires or someone deletes the photo in another tab, hide the result and reload the gallery. When leaving a profile, revoke object URLs for photos fetched through authenticated requests.
