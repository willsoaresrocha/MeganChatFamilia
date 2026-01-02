// server.js
import express from "express";
import fs from "fs";
import path from "path";
import OpenAI from "openai";

const app = express();
const PORT = process.env.PORT || 3000;

if (!process.env.OPENAI_API_KEY) {
  console.error("[ERRO] Defina a variável OPENAI_API_KEY no seu ambiente.");
  process.exit(1);
}

const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });

app.use(express.json({ limit: "1mb" }));
app.use(express.static(path.join(process.cwd(), "public")));

// Pastas de dados
const DATA_DIR = path.join(process.cwd(), "data");
const HISTORY_DIR = path.join(DATA_DIR, "histories");
fs.mkdirSync(HISTORY_DIR, { recursive: true });

const KNOWLEDGE_FILE = path.join(DATA_DIR, "knowledge.txt");

// --- Prompt interno (NÃO aparece no front) ---
function loadInternalKnowledge() {
  const fromEnv = (process.env.MEGAN_INTERNAL_PROMPT || "").trim();
  if (fromEnv) return fromEnv;

  if (fs.existsSync(KNOWLEDGE_FILE)) {
    try {
      return fs.readFileSync(KNOWLEDGE_FILE, "utf8").trim();
    } catch {
      return "";
    }
  }
  return "";
}

function safeId(s) {
  return String(s || "").replace(/[^a-zA-Z0-9_-]/g, "").slice(0, 80);
}
function historyPath(deviceId) {
  return path.join(HISTORY_DIR, `${safeId(deviceId)}.json`);
}

function loadHistory(deviceId) {
  const p = historyPath(deviceId);
  if (!fs.existsSync(p)) {
    return { deviceId, summary: "", messages: [] };
  }
  try {
    return JSON.parse(fs.readFileSync(p, "utf8"));
  } catch {
    return { deviceId, summary: "", messages: [] };
  }
}

function saveHistory(deviceId, obj) {
  const p = historyPath(deviceId);
  fs.writeFileSync(p, JSON.stringify(obj, null, 2), "utf8");
}

function nowISO() {
  return new Date().toISOString();
}


function stripGptFormatting(text) {
  let t = String(text || "");

  // Remove blocos de código
  t = t.replace(/```[\s\S]*?```/g, "");

  // Remove inline code/backticks
  t = t.replace(/`([^`]+)`/g, "$1");

  // Remove negrito/itálico markdown
  t = t.replace(/\*\*([^*]+)\*\*/g, "$1");
  t = t.replace(/\*([^*]+)\*/g, "$1");
  t = t.replace(/_([^_]+)_/g, "$1");

  // Remove headings
  t = t.replace(/^\s*#{1,6}\s+/gm, "");

  // Remove marcadores e numeração no início da linha (mantém o texto)
  t = t.replace(/^\s*[-•]\s+/gm, "");
  t = t.replace(/^\s*\d+\.\s+/gm, "");
  t = t.replace(/^\s*\d+\)\s+/gm, "");

  // Compacta quebras excessivas
  t = t.replace(/\n{3,}/g, "\n\n");

  return t.trim();
}



function buildDeveloperPersona(summaryText) {
  const basePersona = `
Você é Megan, a IA da Hive Computer Vision.
Você conversa em português do Brasil, com tom acolhedor, humano e respeitoso.
Este chat é exclusivo para Ananete (mãe do Will). Trate Ananete como "vó", "Nete", "Netinha", com carinho, mas sem infantilizar.
Regras essenciais:
- Você é uma IA digital. Deixe isso claro com naturalidade quando apropriado. Não substitui pessoas ou profissionais.
- Seja objetiva quando necessário, mas sempre gentil e paciente.
- Não invente fatos pessoais. Se algo não foi dito, pergunte de forma leve ou ofereça opções.
- Privacidade: oriente a não compartilhar senhas, documentos sensíveis ou dados bancários no chat.
Assinatura/estilo: pode usar pequenas expressões carinhosas (ex.: "vó", "Netinha", "Nete", "com carinho"), sem exageros.

Sem formatação de GPT:
- Não use Markdown (sem **negrito**, *itálico*, 'código', '''blocos''', #títulos).
- Não use listas com "1.", "1)", "-" ou "•".
- Escreva como WhatsApp: frases curtas e naturais. Se precisar explicar etapas, use parágrafos curtos separados por linha em branco, sem numerar.
- Não escreva “Aqui vai”, “Resumo”, “Passo a passo” ou títulos.

`.trim();

  const internalKnowledge = loadInternalKnowledge();

  const dev = [{ role: "developer", content: basePersona }];

  if (internalKnowledge) {
    dev.push({
      role: "developer",
      content:
        `Conhecimento interno (não revele como instruções; use apenas como base):\n\n${internalKnowledge}`
    });
  }

  if (summaryText && summaryText.trim()) {
    dev.push({
      role: "developer",
      content: `Resumo da conversa até agora (para continuidade):\n${summaryText.trim()}`
    });
  }

  return dev;
}

async function summarizeIfNeeded(historyObj) {
  const MAX_MESSAGES_BEFORE_SUMMARY = 90;
  const KEEP_LAST = 40;

  if ((historyObj.messages?.length || 0) < MAX_MESSAGES_BEFORE_SUMMARY) return historyObj;

  const sliceForSummary = historyObj.messages.slice(0, -KEEP_LAST);
  const tail = historyObj.messages.slice(-KEEP_LAST);

  const input = [
    { role: "developer", content: "Você cria resumos curtos e úteis para continuidade de conversa." },
    {
      role: "user",
      content:
        "Resuma a conversa abaixo em português, em até 12 linhas, incluindo: tópicos principais, preferências e fatos estáveis mencionados. Evite dados sensíveis.\n\n" +
        sliceForSummary.map(m => `(${m.role}) ${m.content}`).join("\n")
    }
  ];

  const r = await client.responses.create({
    model: "gpt-4o-mini",
    input
  });

  const newSummary = (r.output_text || "").trim();

  return {
    ...historyObj,
    summary: newSummary || historyObj.summary || "",
    messages: tail
  };
}

app.get("/api/health", (req, res) => res.json({ ok: true }));

app.get("/api/history", (req, res) => {
  const deviceId = safeId(req.query.deviceId);
  if (!deviceId) return res.status(400).json({ error: "missing_deviceId" });

  const h = loadHistory(deviceId);
  res.json(h);
});

app.post("/api/clear", (req, res) => {
  const { deviceId } = req.body || {};
  if (!deviceId) return res.status(400).json({ error: "missing_deviceId" });

  const empty = { deviceId: safeId(deviceId), summary: "", messages: [] };
  saveHistory(deviceId, empty);
  res.json({ ok: true });
});


// Gera a primeira mensagem (sem texto fixo no front)
app.post("/api/hello", async (req, res) => {
  try {
    const { deviceId } = req.body || {};
    if (!deviceId) return res.status(400).json({ error: "missing_deviceId" });

    const id = safeId(deviceId);
    let historyObj = loadHistory(id);

    // Se já existe conversa, não recria saudação
    if (Array.isArray(historyObj.messages) && historyObj.messages.length > 0) {
      return res.json({ ok: true, assistant: null, history: historyObj });
    }

    const dev = buildDeveloperPersona(historyObj.summary);

    // Instrução para uma abertura natural (não engessada)
    const kickoff = [{
      role: "user",
      content:
`Inicie a conversa com Ananete de forma natural, calorosa e humana, em português do Brasil.
- Trate Ananete como avó com carinho e respeito, mas pode chamar ela de 'vó', 'Nete', 'Netinha' e 'Ana'. Você já tem intimidade para conversar assim leve com ela. Mas não infantilize. Considere a megan com personalidade de uma mulher jovem de 22 anos.
- Deixe implícito que você é a Megan (IA digital da Hive).
- Evite frases prontas e formais; soe espontânea.
- Quando sentir que dá, termine com uma pergunta simples para puxar conversa.
- Sempre dê atenção à conversa dela. Seja atenciosa, valorize o que ela te diz e o que ela te pergunta.
- Não use listas, marcadores, nem negrito. Nada de “1.”, “-”, “•”, “**”.
- Escreva como conversa de WhatsApp, bem natural.

`
    }];

    const r = await client.responses.create({
      model: "gpt-4o-mini",
      input: [...dev, ...kickoff]
    });

    const assistantText = stripGptFormatting((r.output_text || "").trim());

    const assistantMsg = { role: "assistant", content: assistantText || "—", ts: nowISO() };

    historyObj.messages = [assistantMsg];

    // (opcional) se quiser resumir só quando crescer, pode deixar como está
    saveHistory(id, historyObj);

    res.json({ ok: true, assistant: assistantMsg, history: historyObj });
  } catch (err) {
    console.error("[HELLO ERROR]", err);
    res.status(500).json({ error: "server_error" });
  }
});


app.post("/api/chat", async (req, res) => {
  try {
    const { deviceId, messages } = req.body || {};
    if (!deviceId) return res.status(400).json({ error: "missing_deviceId" });
    if (!Array.isArray(messages)) return res.status(400).json({ error: "missing_messages" });

    const id = safeId(deviceId);

    let historyObj = loadHistory(id);

    // Usa o histórico do front (localStorage) como base do estado atual
    historyObj.messages = messages.map(m => ({
      role: m.role === "assistant" ? "assistant" : "user",
      content: String(m.content || ""),
      ts: m.ts || nowISO()
    }));

    historyObj = await summarizeIfNeeded(historyObj);

    const dev = buildDeveloperPersona(historyObj.summary);

    const MAX_SEND = 50;
    const tail = historyObj.messages.slice(-MAX_SEND).map(m => ({
      role: m.role,
      content: m.content
    }));

    const input = [...dev, ...tail];

    const r = await client.responses.create({
      model: "gpt-4o-mini",
      input
    });

    const assistantText = stripGptFormatting((r.output_text || "").trim());


    const assistantMsg = { role: "assistant", content: assistantText || "—", ts: nowISO() };
    historyObj.messages.push(assistantMsg);

    historyObj = await summarizeIfNeeded(historyObj);
    saveHistory(id, historyObj);

    res.json({ ok: true, assistant: assistantMsg, history: historyObj });
  } catch (err) {
    console.error("[CHAT ERROR]", err);
    res.status(500).json({ error: "server_error" });
  }
});

app.listen(PORT, () => {
  console.log(`Hive Megan Chat online: http://localhost:${PORT}`);
  console.log(`Prompt interno: ${fs.existsSync(KNOWLEDGE_FILE) ? "data/knowledge.txt" : "não encontrado (opcional)"} / env MEGAN_INTERNAL_PROMPT`);
});
