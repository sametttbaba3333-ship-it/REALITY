import dotenv from "dotenv";
dotenv.config();

import express from "express";
import path from "path";
import { fileURLToPath } from "url";
import { GoogleGenAI } from "@google/genai";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const ALLOWED_MIME_TYPES = new Set([
  "image/jpeg",
  "image/png",
  "image/webp",
  "image/heic",
  "image/heif",
  "image/gif",
]);

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: { headers: { "User-Agent": "aistudio-build" } },
});

const ANALYSIS_SCHEMA = {
  type: "object",
  properties: {
    title: {
      type: "string",
      description: "Tanımlanan nesne, bitki, mimari yapı veya teknik sembolün Türkçe en yaygın adı.",
    },
    scientificOrTechnicalName: {
      type: "string",
      description: "Bilimsel Latince adı, mimari dönem/terim veya uluslararası standart/kod (örn. Monstera deliciosa, IEC 60204-1, Osmanlı Mukarnası). Bilinmiyorsa boş bırakılabilir.",
    },
    category: {
      type: "string",
      enum: ["bitki", "mimari", "teknik", "nesne", "belirsiz"],
      description: "Görselin ana kategorisi.",
    },
    confidenceLevel: {
      type: "string",
      enum: ["yuksek", "orta", "dusuk"],
      description: "Modelin görsel tanımlamadan duyduğu dürüst güven düzeyi.",
    },
    confidenceSummary: {
      type: "string",
      description: "Güven düzeyinin kısa gerekçesi (ör. 'Belirgin yaprak delikleri net görünüyor' veya 'Açı ve ışık nedeniyle tür kesinleştirilemiyor').",
    },
    uncertaintyNote: {
      type: "string",
      description: "Güven düzeyi orta veya düşükse açık belirsizlik uyarısı ve kesinleştirmek için önerilen ek açı/detay. Yüksekse boş string.",
    },
    summary: {
      type: "string",
      description: "2-3 cümlelik sade, bilgilendirici ve anlaşılır Türkçe özet.",
    },
    distinguishingFeatures: {
      type: "array",
      items: { type: "string" },
      description: "Görselde doğrudan seçilebilen 3-5 ayırt edici özellik.",
    },
    practicalDetails: {
      type: "array",
      items: {
        type: "object",
        properties: {
          label: { type: "string", description: "Başlık (ör. Işık, Sulama, Malzeme, Dönem, Anlam, Güvenlik, Kullanım)." },
          value: { type: "string", description: "Kısa ve net bilgi değeri." },
        },
        required: ["label", "value"],
      },
      description: "Kategoriye özel 4-6 pratik bilgi satırı (bitki için bakım, mimari için dönem/malzeme/yapı, teknik sembol için standart/anlam/güvenlik, nesne için kullanım/dönem/materyal).",
    },
    contextNote: {
      type: "string",
      description: "Tarihsel, çevresel, kültürel veya teknik bağlam notu (2-3 cümle).",
    },
    safetyOrCaution: {
      type: "string",
      description: "Varsa önemli bir uyarı (ör. evcil hayvanlar için toksik bitki, yüksek gerilim tehlikesi, kırılgan tarihi yapı). Yoksa boş string.",
    },
    alternatives: {
      type: "array",
      items: {
        type: "object",
        properties: {
          name: { type: "string" },
          reason: { type: "string" },
        },
        required: ["name", "reason"],
      },
      description: "Benzerlik gösteren veya karıştırılabilecek 1-3 olası alternatif.",
    },
    suggestedQuestions: {
      type: "array",
      items: { type: "string" },
      description: "Kullanıcının merak edip sorabileceği 3 kısa Türkçe takip sorusu.",
    },
    deepAnalysis: {
      type: "object",
      properties: {
        originAndEvolution: {
          type: "string",
          description: "Köken, coğrafi yayılım veya teknik/mimari gelişim analizi.",
        },
        structuralOrBotanicalBreakdown: {
          type: "string",
          description: "Ayrıntılı yapısal, botanik veya mühendislik çözümlemesi.",
        },
        fieldTips: {
          type: "array",
          items: { type: "string" },
          description: "Sahada veya günlük yaşamda dikkat edilmesi gereken 3 uzman ipucu.",
        },
        relatedPackTitle: {
          type: "string",
          description: "Bu keşfin ait olduğu bilgi paketi önerisi (ör. 'Akdeniz ve İç Mekân Bitkileri Rehberi').",
        },
      },
      required: ["originAndEvolution", "structuralOrBotanicalBreakdown", "fieldTips", "relatedPackTitle"],
    },
  },
  required: [
    "title",
    "scientificOrTechnicalName",
    "category",
    "confidenceLevel",
    "confidenceSummary",
    "uncertaintyNote",
    "summary",
    "distinguishingFeatures",
    "practicalDetails",
    "contextNote",
    "safetyOrCaution",
    "alternatives",
    "suggestedQuestions",
  ],
};

function sanitizeBase64(raw: string): string {
  const commaIdx = raw.indexOf(",");
  if (raw.startsWith("data:") && commaIdx !== -1) {
    return raw.slice(commaIdx + 1).trim();
  }
  return raw.trim();
}

const app = express();
app.use(express.json({ limit: "15mb" }));

app.post("/api/analyze", async (req, res) => {
  try {
    if (!process.env.GEMINI_API_KEY) {
      return res.status(503).json({
        error: "Sunucu tarafında Gemini API anahtarı yapılandırılmamış.",
      });
    }

    const { imageBase64, mimeType, focusCategory = "tumu", deepAnalysis = false } = req.body ?? {};

    if (typeof imageBase64 !== "string" || imageBase64.length < 100) {
      return res.status(400).json({ error: "Geçerli bir görsel verisi gönderilmedi." });
    }

    const normalizedMime = typeof mimeType === "string" ? mimeType.toLowerCase().split(";")[0].trim() : "image/jpeg";
    if (!ALLOWED_MIME_TYPES.has(normalizedMime)) {
      return res.status(400).json({ error: "Desteklenmeyen görsel formatı. JPEG, PNG veya WebP kullanın." });
    }

    const cleanBase64 = sanitizeBase64(imageBase64);
    if (cleanBase64.length > 14_000_000) {
      return res.status(413).json({ error: "Görsel boyutu çok büyük. Lütfen daha küçük bir fotoğraf seçin." });
    }

    const focusLabels: Record<string, string> = {
      tumu: "Genel görsel keşif (bitki, mimari, teknik sembol veya günlük nesne olabilir)",
      bitki: "Öncelikli odak: Bitki, ağaç, yaprak veya çiçek tanımlama ve bakım bilgisi",
      mimari: "Öncelikli odak: Mimari yapı, üslup, dönem, taş/malzeme ve süsleme detayları",
      teknik: "Öncelikli odak: Teknik semboller, elektrik/endüstriyel işaretler, etiketler ve güvenlik uyarıları",
      nesne: "Öncelikli odak: Nesne, araç, tasarım ürünü veya tarihi eşya tanımlama",
    };

    const focusInstruction = focusLabels[String(focusCategory)] ?? focusLabels.tumu;

    const systemInstruction = `Sen REALITY adlı görsel keşif uygulamasının analiz motorusun. Temel ilken: "Gördüğün dünyayı keşfet."
Görevin: Kullanıcının kamerasından veya galerisinden gönderdiği fotoğrafı dikkatle inceleyip Türkçe olarak doğru, sade, anlaşılır ve dürüst bir bilgi kartı hazırlamak.

Kurallar:
1. Yanıtın tamamen akıcı ve doğal Türkçe olmalı.
2. Emin olmadığın durumlarda ASLA kesinlik iddia etme. Görsel bulanıksa, ışık kötüyse, nesne kısmen görünüyorsa veya birden çok yakın tür/model olasıysa confidenceLevel değerini "orta" veya "dusuk" yap; uncertaintyNote alanında belirsizliği açıkça yaz ve daha net tanımlama için kullanıcının hangi açıdan fotoğraf çekmesi gerektiğini söyle; alternatives dizisine karıştırılabilecek adayları ekle.
3. Fotoğrafta birden fazla teknik sembol veya etiket varsa (ör. bir makine plakası), her önemli sembolü practicalDetails içinde tek tek açıkla.
4. Bitkilerde toksisite, teknik sembollerde elektrik/basınç/tehlike gibi hayati bir uyarı varsa safetyOrCaution alanını mutlaka doldur.
5. ${deepAnalysis ? "Bu istek için DERİN ANALİZ (Premium) aktif: deepAnalysis nesnesini eksiksiz ve uzman düzeyinde doldur." : "Temel analiz isteniyor: deepAnalysis alanını isteğe bağlı olarak boş bırakabilir veya kısa tutabilirsin."}`;

    const promptText = `Bu görseli incele ve REALITY bilgi kartı olarak analiz et.
Kullanıcı odağı: ${focusInstruction}.
${deepAnalysis ? "Kullanıcı Premium Derin Analiz istedi; köken, yapısal/botanik/mühendislik çözümleme ve saha ipuçlarını ayrıntılı olarak hazırla." : "Önce temel ve net bir bilgi kartı oluştur."}`;

    const interaction = await ai.interactions.create({
      model: "gemini-helium",
      system_instruction: systemInstruction,
      input: [
        {
          type: "image",
          mime_type: normalizedMime,
          data: cleanBase64,
        },
        {
          type: "text",
          text: promptText,
        },
      ],
      response_format: {
        type: "text",
        mime_type: "application/json",
        schema: ANALYSIS_SCHEMA,
      },
      generation_config: {
        thinking_level: deepAnalysis ? "medium" : "low",
      },
      store: false,
    });

    const rawText = interaction.output_text?.trim();
    if (!rawText) {
      return res.status(502).json({ error: "Görsel analizinden boş yanıt döndü. Lütfen tekrar deneyin." });
    }

    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(rawText);
    } catch {
      return res.status(502).json({ error: "Analiz sonucu işlenemedi. Lütfen tekrar deneyin." });
    }

    return res.json({ result: parsed });
  } catch (err: unknown) {
    console.error("Analyze API error:", err);
    const status = (err as { status?: number })?.status;
    if (status === 429) {
      return res.status(429).json({
        error: "Şu anda çok fazla istek alındı. Lütfen birkaç saniye sonra tekrar deneyin.",
      });
    }
    if (status === 400 || status === 403) {
      return res.status(status).json({
        error: "Görsel analiz servisine erişilemedi. Lütfen API anahtarı ayarlarını kontrol edin.",
      });
    }
    return res.status(500).json({
      error: "Görsel analiz sırasında beklenmeyen bir hata oluştu. Lütfen tekrar deneyin.",
    });
  }
});

app.post("/api/ask", async (req, res) => {
  try {
    if (!process.env.GEMINI_API_KEY) {
      return res.status(503).json({
        error: "Sunucu tarafında Gemini API anahtarı yapılandırılmamış.",
      });
    }

    const { discoveryTitle, scientificName, category, summary, question, imageBase64, mimeType } = req.body ?? {};
    if (typeof question !== "string" || question.trim().length < 2) {
      return res.status(400).json({ error: "Lütfen geçerli bir soru yazın." });
    }

    const safeQuestion = question.trim().slice(0, 400);
    const contextParts = [
      `Keşfedilen öğe: ${String(discoveryTitle || "Bilinmeyen öğe").slice(0, 120)}`,
      scientificName ? `Bilimsel/Teknik ad: ${String(scientificName).slice(0, 120)}` : "",
      category ? `Kategori: ${String(category).slice(0, 40)}` : "",
      summary ? `Özet: ${String(summary).slice(0, 600)}` : "",
    ]
      .filter(Boolean)
      .join("\n");

    const inputBlocks: Array<{ type: "image"; mime_type: string; data: string } | { type: "text"; text: string }> = [];

    if (typeof imageBase64 === "string" && imageBase64.length > 100 && imageBase64.length < 14_000_000) {
      const normalizedMime = typeof mimeType === "string" ? mimeType.toLowerCase().split(";")[0].trim() : "image/jpeg";
      if (ALLOWED_MIME_TYPES.has(normalizedMime)) {
        inputBlocks.push({
          type: "image",
          mime_type: normalizedMime,
          data: sanitizeBase64(imageBase64),
        });
      }
    }

    inputBlocks.push({
      type: "text",
      text: `${contextParts}\n\nKullanıcının sorusu: ${safeQuestion}`,
    });

    const interaction = await ai.interactions.create({
      model: "gemini-helium",
      system_instruction:
        "Sen REALITY uygulamasının görsel bilgi rehberisin. Kullanıcının keşfettiği nesne, bitki, mimari yapı veya teknik sembol hakkındaki takip sorusunu sade, doğru ve pratik bir Türkçe ile 2-4 cümlede yanıtla. Kesin olmayan durumlarda belirsizliği açıkça belirt. Markdown başlığı veya yıldız işaretleri kullanmadan düz ve okunabilir paragraf olarak yanıtla.",
      input: inputBlocks,
      generation_config: {
        thinking_level: "low",
      },
      store: false,
    });

    const answer = interaction.output_text?.trim();
    if (!answer) {
      return res.status(502).json({ error: "Soru yanıtlanamadı. Lütfen tekrar deneyin." });
    }

    return res.json({ answer });
  } catch (err: unknown) {
    console.error("Ask API error:", err);
    return res.status(500).json({ error: "Yanıt alınırken bir sorun oluştu. Lütfen tekrar deneyin." });
  }
});

async function startServer() {
  if (process.env.NODE_ENV !== "production") {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, "dist");
    app.use(express.static(distPath));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`REALITY server running on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
