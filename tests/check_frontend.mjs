import fs from "node:fs";
import vm from "node:vm";

const pages = ["web/index.html", "web/chat.html"];

for (const page of pages) {
  const html = fs.readFileSync(page, "utf8");
  const scripts = [...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/gi)];

  for (const [index, match] of scripts.entries()) {
    new vm.Script(match[1], { filename: `${page}:inline-${index + 1}` });
  }

  if (!/<meta\s+name=["']viewport["']/i.test(html)) {
    throw new Error(`${page} is missing a viewport meta tag`);
  }

  console.log(`ok  ${page}: ${scripts.length} inline script(s) parsed`);
}

const app = fs.readFileSync("web/index.html", "utf8");
const requiredIds = [
  "messageLog",
  "actionBody",
  "actionTitle",
  "actionHelp",
  "progressFill",
  "stepLabel",
  "summaryList",
  "readinessTitle",
  "readinessText",
  "apiStatus",
  "offlineBanner",
  "retryApi",
];

for (const id of requiredIds) {
  if (!new RegExp(`id=["']${id}["']`).test(app)) {
    throw new Error(`web/index.html is missing #${id}`);
  }
}

const apiContractKeys = [
  "qlora_training_ready",
  "lora_training_ready",
  "gguf_export_ready",
  "total_loaded",
  "max_upload_mb",
  "download_url",
  "train_records",
];

for (const key of apiContractKeys) {
  if (!app.includes(key)) {
    throw new Error(`web/index.html does not consume API field ${key}`);
  }
}

console.log(`ok  web/index.html: ${requiredIds.length} required controls present`);
console.log(`ok  web/index.html: ${apiContractKeys.length} API contract fields consumed`);
