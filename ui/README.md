# Web UI

React and TypeScript run behind a same-origin Vite proxy. Start the [GPU backend](../docs/running-cuda.md) first. Use a recent Node.js release with npm.

```sh
npm ci
npm run dev
```

Open [localhost:5173](http://localhost:5173) and enter the operator code. **Add photos** works with the camera off. In **Identify** and **Find candidates**, choose **Start camera → Live identification** to display face boxes and names directly on the mirrored preview. An unknown person gets a white box. A stable match gets a green box and the enrolled display name. In **Verify**, the preview shows boxes only. Choose **Single capture** to keep the preview in the browser until a manual comparison. Use **Photo gallery** to inspect records, add a reference photo, choose an account for Verify or delete a profile.

## Checks

```sh
npm run generate
npm run build
npx playwright install chromium
npm test
```

The desktop and mobile tests use a simulated API and virtual webcam. The following opt-in smoke test uses the running GPU API, adds a temporary synthetic profile through the UI and removes it. Use a separate test gallery with the fourth fixture identity absent, a matching experimental policy and `FACE_TOKEN` set in the test shell. Chromium reads only the generated video stream.

```sh
(cd ../backend && uv run --locked python ../scripts/virtual_camera.py)
npm run test:live
```

Use `npm run test:live -- --timing` to measure 20 additional clicks per mode from an active preview. The client times the rendered decision text after a pair of animation frames. These times include browser automation overhead.

[Screen specification](../docs/ui.md) · [HTTP contract](../docs/api.md) · [Test evidence](../docs/benchmarks.md)
