// Make sure you've reviewd the README.md file to understand the task and the RAG flow

import { readdir } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { QueryTypes } from 'sequelize';
import { extractPdfText, chunkText } from './pdfLoader';
import { embedText } from './embeddingService';
import {
  buildCasualPrompt,
  classifyIntent,
  generateAnswer,
  judgeChunkRelevance,
  judgeRelevance,
} from './llmService';
import { appendTurn, formatHistory, getHistory } from './conversationService';
import { KnowledgeBase, sequelize } from '../models';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PDF_DIR = path.join(__dirname, '../knowledge_pdfs');
const PDF_SOURCE = 'pdf';

const ARTICLE_SOURCE = 'article';
const ARTICLE_BASE_URL =
  'https://gist.githubusercontent.com/JonaCodes/394d01021d1be03c9fe98cd9696f5cf3/raw';
const ARTICLE_IDS = [
  'military-deployment-report',
  'urban-commuting',
  'hover-polo',
  'warehousing',
  'consumer-safety',
];

const SLACK_SOURCE = 'slack';
const SLACK_BASE_URL = 'https://lev-boots-slack-api.jona-581.workers.dev';
const SLACK_CHANNELS = ['lab-notes', 'engineering', 'offtopic'];
const SLACK_REQUEST_DELAY_MS = 300;
const SLACK_RATE_LIMIT_RETRY_MS = 2000;
const SLACK_MESSAGES_PER_CHUNK = 10;

export interface SlackMessage {
  user: string;
  role: string;
  text: string;
}

interface SlackPage {
  total: number;
  items: SlackMessage[];
}

const sleep = (ms: number): Promise<void> =>
  new Promise((resolve) => setTimeout(resolve, ms));

const fetchSlackPage = async (
  channel: string,
  page: number
): Promise<SlackPage> => {
  const url = `${SLACK_BASE_URL}/?channel=${channel}&page=${page}`;

  for (;;) {
    const response = await fetch(url);
    if (response.status === 429) {
      await sleep(SLACK_RATE_LIMIT_RETRY_MS);
      continue;
    }
    if (!response.ok) {
      throw new Error(
        `Failed to fetch Slack channel "${channel}" page ${page}: ${response.status} ${response.statusText}`
      );
    }
    return response.json();
  }
};

const fetchAllSlackMessages = async (
  channel: string
): Promise<SlackMessage[]> => {
  const messages: SlackMessage[] = [];
  let page = 1;

  for (;;) {
    const data = await fetchSlackPage(channel, page);
    messages.push(...data.items);

    if (data.items.length === 0 || messages.length >= data.total) break;

    page++;
    await sleep(SLACK_REQUEST_DELAY_MS);
  }

  return messages;
};

const storeChunks = async (
  source: string,
  sourceId: string,
  chunks: string[]
): Promise<void> => {
  for (let chunkIndex = 0; chunkIndex < chunks.length; chunkIndex++) {
    const existing = await KnowledgeBase.findOne({
      where: { source, source_id: sourceId, chunk_index: chunkIndex },
    });
    if (existing) continue;

    const chunk_content = chunks[chunkIndex];

    const { relevant, reason } = await judgeChunkRelevance(chunk_content);
    if (!relevant) {
      console.log(`[Gatekeeper] Rejected ${source}/${sourceId} chunk #${chunkIndex}: ${reason}`);
      continue;
    }

    const embeddings_768 = await embedText(chunk_content);

    // Sequelize's ARRAY(REAL) type serializes to Postgres array syntax
    // ("{...}"), but the pgvector "vector" column requires "[...]" syntax,
    // so this insert bypasses the ORM's type coercion for that column.
    await sequelize.query(
      `INSERT INTO knowledge_base
         (source, source_id, chunk_index, chunk_content, embeddings_768, created_at, updated_at)
       VALUES
         (:source, :source_id, :chunk_index, :chunk_content, :embedding::vector, NOW(), NOW())`,
      {
        replacements: {
          source,
          source_id: sourceId,
          chunk_index: chunkIndex,
          chunk_content,
          embedding: `[${embeddings_768.join(',')}]`,
        },
      }
    );
  }
};

const loadPdfs = async (): Promise<void> => {
  const files = (await readdir(PDF_DIR)).filter((file) =>
    file.toLowerCase().endsWith('.pdf')
  );

  for (const file of files) {
    const text = await extractPdfText(path.join(PDF_DIR, file));
    const chunks = chunkText(text);

    await storeChunks(PDF_SOURCE, file, chunks);

    console.log(`Loaded ${chunks.length} chunks from ${file}`);
  }
};

const loadArticles = async (): Promise<void> => {
  for (let i = 0; i < ARTICLE_IDS.length; i++) {
    const articleId = ARTICLE_IDS[i];
    const url = `${ARTICLE_BASE_URL}/article-${i + 1}_${articleId}.md`;

    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(
        `Failed to fetch article "${articleId}": ${response.status} ${response.statusText}`
      );
    }
    const text = await response.text();
    const chunks = chunkText(text);

    await storeChunks(ARTICLE_SOURCE, articleId, chunks);

    console.log(`Loaded ${chunks.length} chunks from article: ${articleId}`);
  }
};

export const chunkSlackMessages = (
  messages: SlackMessage[],
  messagesPerChunk: number
): string[] => {
  const chunks: string[] = [];

  for (let i = 0; i < messages.length; i += messagesPerChunk) {
    const batch = messages.slice(i, i + messagesPerChunk);
    chunks.push(
      batch.map((message) => `[${message.user} (${message.role})]: ${message.text}`).join('\n')
    );
  }

  return chunks;
};

const loadSlack = async (): Promise<void> => {
  for (const channel of SLACK_CHANNELS) {
    const messages = await fetchAllSlackMessages(channel);
    const chunks = chunkSlackMessages(messages, SLACK_MESSAGES_PER_CHUNK);

    await storeChunks(SLACK_SOURCE, channel, chunks);

    console.log(`Loaded ${chunks.length} chunks from Slack channel: ${channel}`);
  }
};

export const loadAllData = async () => {
  await loadPdfs();
  await loadArticles();
  await loadSlack();
};

const TOP_K = 5;

// Cosine distance from pgvector's `<=>` operator, range [0,2] (0 = identical
// direction, 2 = opposite). Chunks farther than this are treated as
// irrelevant. Tuned empirically against gemini-embedding-001 on this corpus.
const DISTANCE_THRESHOLD = 0.65;

const NOT_FOUND_RESPONSE =
  "I don't know — this doesn't appear to be covered in the Lev-Boots knowledge base.";

const findSimilarChunks = async (
  queryEmbedding: number[]
): Promise<{ chunk_content: string; distance: number }[]> => {
  return sequelize.query<{ chunk_content: string; distance: number }>(
    `SELECT chunk_content, embeddings_768 <=> :queryEmbedding::vector AS distance
     FROM knowledge_base
     ORDER BY embeddings_768 <=> :queryEmbedding::vector
     LIMIT :topK`,
    {
      replacements: {
        queryEmbedding: `[${queryEmbedding.join(',')}]`,
        topK: TOP_K,
      },
      type: QueryTypes.SELECT,
    }
  );
};

const buildPrompt = (userQuestion: string, context: string, historyText: string): string =>
  `You are a helpful assistant answering questions about Lev-Boots (levitation boots) using only the context below.

Recent conversation:
${historyText || '(none)'}

Context:
${context}

Question: ${userQuestion}

Answer using only the information in the context above. If the answer cannot be found in the context, say you don't know.`;

export const ask = async (userQuestion: string): Promise<string> => {
  const historyText = formatHistory(getHistory());
  const intent = await classifyIntent(userQuestion, historyText);
  console.log(`[Router] "${userQuestion}" -> ${intent}`);

  let answer: string;

  if (intent === 'OFF_TOPIC') {
    answer = await generateAnswer(buildCasualPrompt(userQuestion, historyText));
  } else {
    const queryEmbedding = await embedText(userQuestion);
    const chunks = await findSimilarChunks(queryEmbedding);
    const relevantChunks = chunks.filter((chunk) => chunk.distance < DISTANCE_THRESHOLD);

    if (relevantChunks.length === 0) {
      answer = NOT_FOUND_RESPONSE;
    } else {
      const context = relevantChunks
        .map((chunk) => chunk.chunk_content)
        .join('\n\n---\n\n');

      const isRelevant = await judgeRelevance(userQuestion, context);
      answer = isRelevant
        ? await generateAnswer(buildPrompt(userQuestion, context, historyText))
        : NOT_FOUND_RESPONSE;
    }
  }

  appendTurn('user', userQuestion);
  appendTurn('assistant', answer);

  return answer;
};
