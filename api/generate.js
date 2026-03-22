const HUGGING_FACE_URL = "https://api-inference.huggingface.co/models";

module.exports = async function handler(req, res) {
  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    return res.status(405).json({ error: "Only POST requests are supported." });
  }

  const token = process.env.HF_API_TOKEN;
  const modelId = process.env.HF_MODEL_ID || "gpt2";

  if (!token) {
    return res.status(500).json({
      error: "Missing HF_API_TOKEN. Add it in Vercel project settings.",
    });
  }

  const {
    prompt = "",
    maxNewTokens = 120,
    temperature = 0.9,
    topP = 0.95,
    topK = 50,
    repetitionPenalty = 1.1,
  } = req.body || {};

  const cleanedPrompt = String(prompt).trim();
  if (!cleanedPrompt) {
    return res.status(400).json({ error: "Prompt is required." });
  }

  try {
    const response = await fetch(
      `${HUGGING_FACE_URL}/${encodeURIComponent(modelId)}`,
      {
        method: "POST",
        headers: {
          Authorization: `Bearer ${token}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          inputs: cleanedPrompt,
          parameters: {
            max_new_tokens: clampNumber(maxNewTokens, 32, 220),
            temperature: clampNumber(temperature, 0.2, 1.5),
            top_p: clampNumber(topP, 0.1, 1),
            top_k: clampNumber(topK, 10, 100),
            repetition_penalty: clampNumber(repetitionPenalty, 1, 1.8),
            do_sample: true,
            return_full_text: true,
          },
          options: {
            wait_for_model: true,
            use_cache: false,
          },
        }),
      },
    );

    const payload = await response.json();
    if (!response.ok) {
      return res.status(response.status).json({
        error:
          payload.error ||
          "Hugging Face inference request failed. Check the model id and token.",
      });
    }

    const rawText = Array.isArray(payload)
      ? payload[0]?.generated_text || ""
      : payload.generated_text || "";

    const text = rawText.startsWith(cleanedPrompt)
      ? rawText.slice(cleanedPrompt.length).trim()
      : rawText.trim();

    return res.status(200).json({
      model: modelId,
      text,
      rawText: rawText.trim(),
    });
  } catch (error) {
    return res.status(500).json({
      error: error.message || "Unexpected generation error.",
    });
  }
};

function clampNumber(value, min, max) {
  const numericValue = Number(value);
  if (Number.isNaN(numericValue)) {
    return min;
  }

  return Math.min(Math.max(numericValue, min), max);
}
