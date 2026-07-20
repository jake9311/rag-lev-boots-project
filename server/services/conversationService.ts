export type ConversationTurn = { role: 'user' | 'assistant'; content: string };

const HISTORY_LIMIT = 5;
let history: ConversationTurn[] = [];

export const getHistory = (): ConversationTurn[] => history;

export const appendTurn = (role: ConversationTurn['role'], content: string): void => {
  history = [...history, { role, content }].slice(-HISTORY_LIMIT);
};

export const formatHistory = (turns: ConversationTurn[]): string =>
  turns.map((turn) => `${turn.role === 'user' ? 'User' : 'Assistant'}: ${turn.content}`).join('\n');
