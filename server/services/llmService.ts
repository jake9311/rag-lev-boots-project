import { GoogleGenAI } from '@google/genai';

const CHAT_MODEL = 'gemini-3.5-flash';

let client: GoogleGenAI | null = null;

const getClient = (): GoogleGenAI => {
  if (!client) {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      throw new Error('GEMINI_API_KEY environment variable is required');
    }
    client = new GoogleGenAI({ apiKey });
  }
  return client;
};

export const generateAnswer = async (prompt: string): Promise<string> => {
  const result = await getClient().models.generateContent({
    model: CHAT_MODEL,
    contents: prompt,
    config: {
      thinkingConfig: { thinkingBudget: 0 },
    },
  });

  return result.text ?? '';
};

const buildJudgePrompt = (userQuestion: string, context: string): string =>
  `You are a strict relevance judge for a RAG system about Lev-Boots (levitation boots).

Context:
${context}

Question: ${userQuestion}

Does the context directly and explicitly answer this question? Do not count loose thematic similarity, analogy, or extrapolation as an answer — only an explicit, direct match counts.

Respond with exactly one word: YES or NO.`;

export const judgeRelevance = async (
  userQuestion: string,
  context: string
): Promise<boolean> => {
  const result = await getClient().models.generateContent({
    model: CHAT_MODEL,
    contents: buildJudgePrompt(userQuestion, context),
    config: {
      thinkingConfig: { thinkingBudget: 0 },
    },
  });

  return (result.text ?? '').trim().toUpperCase().startsWith('YES');
};

const buildChunkGatekeeperPrompt = (chunk: string): string =>
  `You are a strict content-relevance gatekeeper for a knowledge base about Lev-Boots (levitation boots) — their technology, safety, incidents, deployment, and business.

Chunk of text:
"""
${chunk}
"""

Is this chunk relevant to Lev-Boots in any way (technology, safety, performance, incidents, business, or discussions about the product or company)?

Respond in exactly this format, two lines:
RELEVANT: YES or NO
REASON: <one concise sentence explaining your decision>`;

export const judgeChunkRelevance = async (
  chunk: string
): Promise<{ relevant: boolean; reason: string }> => {
  const result = await getClient().models.generateContent({
    model: CHAT_MODEL,
    contents: buildChunkGatekeeperPrompt(chunk),
    config: {
      thinkingConfig: { thinkingBudget: 0 },
    },
  });

  const text = result.text ?? '';
  const relevant = /RELEVANT:\s*YES/i.test(text);
  const reasonMatch = text.match(/REASON:\s*(.+)/i);
  const reason = reasonMatch ? reasonMatch[1].trim() : '(no reason given)';

  return { relevant, reason };
};

const buildIntentPrompt = (userQuestion: string, historyText: string): string =>
  `You are an intent router for a chatbot about Lev-Boots (levitation boots).

Recent conversation:
${historyText || '(none)'}

New message: ${userQuestion}

Considering the conversation so far, is this new message about Lev-Boots (the product, technology, safety, business, incidents, etc.), including follow-up questions that only make sense in that context? Or is it unrelated small talk (greetings, weather, unrelated topics)?

Respond with exactly one word: ON_TOPIC or OFF_TOPIC.`;

export const classifyIntent = async (
  userQuestion: string,
  historyText: string
): Promise<'ON_TOPIC' | 'OFF_TOPIC'> => {
  const result = await getClient().models.generateContent({
    model: CHAT_MODEL,
    contents: buildIntentPrompt(userQuestion, historyText),
    config: {
      thinkingConfig: { thinkingBudget: 0 },
    },
  });

  return (result.text ?? '').trim().toUpperCase().includes('OFF_TOPIC')
    ? 'OFF_TOPIC'
    : 'ON_TOPIC';
};

export const buildCasualPrompt = (userQuestion: string, historyText: string): string =>
  `You are a friendly assistant chatting with a user. This message is casual small talk, not about Lev-Boots.

Recent conversation:
${historyText || '(none)'}

User: ${userQuestion}

Reply naturally and briefly. Do not mention Lev-Boots or a knowledge base unless the user brings it up.`;
