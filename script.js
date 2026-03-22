const form = document.getElementById("generator-form");
const promptInput = document.getElementById("prompt");
const output = document.getElementById("output");
const status = document.getElementById("status");
const generateButton = document.getElementById("generate-btn");
const buttonCopy = document.querySelector(".btn-copy");
const buttonLoader = document.querySelector(".btn-loader");
const sampleButton = document.getElementById("sample-btn");
const copyButton = document.getElementById("copy-btn");
const maxTokensInput = document.getElementById("maxTokens");
const temperatureInput = document.getElementById("temperature");
const topPInput = document.getElementById("topP");

const samplePrompt =
  "Prompt: Describe a monsoon evening in Mumbai in a cinematic tone.\nCompletion:";

sampleButton.addEventListener("click", () => {
  promptInput.value = samplePrompt;
  promptInput.focus();
});

copyButton.addEventListener("click", async () => {
  const text = output.textContent.trim();
  if (!text || text === "Your generated continuation will appear here.") {
    return;
  }

  await navigator.clipboard.writeText(text);
  setStatus("Generated text copied to clipboard.", false);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const prompt = promptInput.value.trim();
  if (!prompt) {
    setStatus("Enter a prompt before generating.", true);
    return;
  }

  setLoading(true);
  setStatus("Generating with your fine-tuned GPT-2 model...", false);
  output.textContent = "Working on your continuation...";

  try {
    const response = await fetch("/api/generate", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        prompt,
        maxNewTokens: maxTokensInput.value,
        temperature: temperatureInput.value,
        topP: topPInput.value,
      }),
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Generation failed.");
    }

    output.textContent = data.text || data.rawText || "The model returned an empty response.";
    copyButton.disabled = false;
    setStatus(`Response generated with ${data.model}.`, false);
  } catch (error) {
    output.textContent = "No output returned.";
    copyButton.disabled = true;
    setStatus(error.message || "Generation failed.", true);
  } finally {
    setLoading(false);
  }
});

function setLoading(isLoading) {
  generateButton.disabled = isLoading;
  if (isLoading) {
    buttonCopy.classList.add("hidden");
    buttonLoader.classList.remove("hidden");
  } else {
    buttonCopy.classList.remove("hidden");
    buttonLoader.classList.add("hidden");
  }
}

function setStatus(message, isError) {
  status.textContent = message;
  status.classList.remove("hidden", "error");
  if (isError) {
    status.classList.add("error");
  }
}
