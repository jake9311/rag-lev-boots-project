import { readFile } from 'node:fs/promises';
import { PDFParse } from 'pdf-parse';

export const extractPdfText = async (filePath: string): Promise<string> => {
  const data = await readFile(filePath);
  const parser = new PDFParse({ data });

  try {
    const result = await parser.getText();
    return result.text;
  } finally {
    await parser.destroy();
  }
};

export const chunkText = (text: string, wordsPerChunk: number = 400): string[] => {
  const words = text.split(/\s+/).filter(Boolean);
  const chunks: string[] = [];

  for (let i = 0; i < words.length; i += wordsPerChunk) {
    chunks.push(words.slice(i, i + wordsPerChunk).join(' '));
  }

  return chunks;
};
