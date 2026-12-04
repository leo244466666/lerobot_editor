// SPDX-License-Identifier: Apache-2.0
import { copyFile, mkdir } from "node:fs/promises";

const entry = import.meta.resolve("@rerun-io/web-viewer");
const target = new URL("../public/rerun/", import.meta.url);
await mkdir(target, { recursive: true });
await copyFile(new URL("re_viewer_bg.wasm", entry), new URL("re_viewer_bg.wasm", target));
