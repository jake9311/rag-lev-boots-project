import { test } from 'node:test';
import assert from 'node:assert/strict';
import { chunkSlackMessages, type SlackMessage } from './ragService';

const makeMessages = (count: number): SlackMessage[] =>
  Array.from({ length: count }, (_, i) => ({
    user: `user${i}`,
    role: 'member',
    text: `message ${i}`,
  }));

test('chunkSlackMessages groups messages into batches of the given size', () => {
  const chunks = chunkSlackMessages(makeMessages(25), 10);

  assert.equal(chunks.length, 3);
  assert.equal(chunks[0].split('\n').length, 10);
  assert.equal(chunks[1].split('\n').length, 10);
  assert.equal(chunks[2].split('\n').length, 5);
});

test('chunkSlackMessages never splits a message across two chunks', () => {
  const chunks = chunkSlackMessages(makeMessages(23), 10);

  for (const chunk of chunks) {
    for (const line of chunk.split('\n')) {
      assert.match(line, /^\[user\d+ \(member\)\]: message \d+$/);
    }
  }
});

test('chunkSlackMessages formats each line as [user (role)]: text', () => {
  const chunks = chunkSlackMessages(
    [{ user: 'jona', role: 'admin', text: 'ship it' }],
    10
  );

  assert.deepEqual(chunks, ['[jona (admin)]: ship it']);
});

test('chunkSlackMessages returns no chunks for an empty channel', () => {
  assert.deepEqual(chunkSlackMessages([], 10), []);
});
