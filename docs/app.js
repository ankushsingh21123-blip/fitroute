import {encode} from "./tokenize.mjs";

const labels = ["Availability", "Home trial", "Delivery status", "Exchange", "Return pickup", "Refund status"];
const message = document.querySelector("#message");
const statusLine = document.querySelector("#status");
const run = document.querySelector("#run");
const prediction = document.querySelector("#prediction");
const examples = [
  message.value,
  "The shirt is too small. Can you send a larger one instead?",
  "Nobody has brought the raincoat I paid for earlier.",
];
const rows = labels.map((label) => {
  const row = document.createElement("div");
  row.className = "score";
  row.innerHTML = '<span></span><div class="track"><div class="fill"></div></div><output>—</output>';
  row.querySelector("span").textContent = label;
  document.querySelector("#scores").append(row);
  return row;
});

let model;
async function loadModel() {
  const ort = await import("./runtime/ort.wasm.min.mjs");
  ort.env.wasm.numThreads = 1;
  const [session, file] = await Promise.all([
    ort.InferenceSession.create("./fitroute.onnx", {executionProviders: ["wasm"]}),
    fetch("./vocab.txt"),
  ]);
  if (!file.ok) throw Error("Vocabulary download failed");
  const vocab = new Map((await file.text()).split(/\r?\n/).map((word, i) => [word, i]));
  return {session, vocab, ort};
}

function display(values) {
  const top = values.indexOf(Math.max(...values));
  prediction.textContent = labels[top];
  rows.forEach((row, i) => {
    const fill = row.querySelector(".fill");
    row.classList.toggle("winner", i === top);
    row.querySelector("output").textContent = values[i].toFixed(3);
    fill.style.left = (50 + Math.min(0, values[i]) * 50) + "%";
    fill.style.width = Math.min(1, Math.abs(values[i])) * 50 + "%";
  });
}

function reset() {
  prediction.textContent = "Waiting for input";
  rows.forEach(row => {
    row.classList.remove("winner");
    row.querySelector("output").textContent = "—";
    row.querySelector(".fill").style.width = "0";
  });
}

async function infer(event) {
  event.preventDefault();
  const text = message.value.trim();
  if (!text || run.disabled) return;
  reset();
  run.disabled = true;
  statusLine.textContent = model ? "Computing locally…" : "Loading the model and runtime (about 30 MB)…";
  try {
    model ??= loadModel();
    const {session, vocab, ort} = await model;
    const {ids, mask, clipped} = encode(text, vocab);
    const tensor = values => new ort.Tensor("int64", BigInt64Array.from(values, BigInt), [1, 48]);
    const output = await session.run({ids: tensor(ids), mask: tensor(mask)});
    if (message.value.trim() === text) {
      display(Array.from(output.cosine.data));
      statusLine.textContent = clipped ? "Used the first 46 wordpieces only. Try shortening the message."
                                      : "Processed in this browser. The message stays on your device.";
      if (text === examples[2]) {
        statusLine.textContent = "Expected label: delivery status. This customer is still waiting for an order. The word “paid” can make this example difficult.";
      }
    }
  } catch (error) {
    model = undefined;
    console.error(error);
    statusLine.textContent = "Could not run locally. Check your connection and use a current browser with WebAssembly support.";
    prediction.textContent = "Model unavailable";
  } finally {
    run.disabled = !message.value.trim();
  }
}

function edited() {
  reset();
  run.disabled = !message.value.trim();
  statusLine.textContent = model ? "Ready to run locally. English only." : "First run downloads about 30 MB. Your text stays here.";
}

document.querySelectorAll(".examples button").forEach((button, i) => {
  button.addEventListener("click", () => {
    message.value = examples[i];
    edited();
    message.focus();
  });
});
message.addEventListener("input", edited);
document.querySelector("form").addEventListener("submit", infer);
edited();
