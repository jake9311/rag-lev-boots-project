import { test, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { appendTurn, formatHistory, getHistory } from './conversationService';

// The history is module-level state, so each test starts by draining it.
beforeEach(() => {
  while (getHistory().length > 0) {
    getHistory().pop();
  }
});

test('appendTurn accumulates turns in order', () => {
  appendTurn('user', 'How do levboots work?');
  appendTurn('assistant', 'They use localized gravity reversal.');

  assert.deepEqual(getHistory(), [
    { role: 'user', content: 'How do levboots work?' },
    { role: 'assistant', content: 'They use localized gravity reversal.' },
  ]);
});

test('appendTurn caps history at the last 5 turns', () => {
  for (let i = 1; i <= 7; i++) {
    appendTurn('user', `message ${i}`);
  }

  const history = getHistory();
  assert.equal(history.length, 5);
  assert.deepEqual(
    history.map((turn) => turn.content),
    ['message 3', 'message 4', 'message 5', 'message 6', 'message 7']
  );
});

test('formatHistory renders turns as labeled lines', () => {
  const text = formatHistory([
    { role: 'user', content: 'What about its price?' },
    { role: 'assistant', content: 'It costs $500.' },
  ]);

  assert.equal(text, 'User: What about its price?\nAssistant: It costs $500.');
});

test('formatHistory returns an empty string for no turns', () => {
  assert.equal(formatHistory([]), '');
});
