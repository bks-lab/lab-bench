// node --test bench/lib/*.test.mjs: raw prompt templates of the local arms (plan/t12.md, template rule)
import test from 'node:test';
import assert from 'node:assert/strict';
import { rawPrompt, TEMPLATES } from './templates.mjs';

test('inkling2 follows the turn markers of the Ollama renderer inkling2 (v0.40.19)', () => {
  // model/renderers/inkling2.go: system, then the effort line before the first non-system turn, then user.
  // Thinking off: effort 0 plus an empty thinking part, the way the renderer writes a past model turn
  // (<|message_model|><|content_thinking|>...<|end_message|>, then <|message_model|><|content_text|>).
  assert.ok(TEMPLATES.includes('inkling2'));
  assert.equal(
    rawPrompt('inkling2', 'SYS', 'USER', 'Answer: **'),
    '<|message_system|><|content_text|>SYS<|end_message|>'
      + '<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>'
      + '<|message_user|><|content_text|>USER<|end_message|>'
      + '<|message_model|><|content_thinking|><|end_message|>'
      + '<|message_model|><|content_text|>Answer: **',
  );
});

test('the existing templates stay as measured in October', () => {
  assert.ok(rawPrompt('chatml', 's', 'u').endsWith('<|im_start|>assistant\n<think>\n\n</think>\n\n'));
  assert.ok(rawPrompt('gemma4', 's', 'u').endsWith('<|turn>model\n<|channel>thought\n<channel|>'));
  assert.throws(() => rawPrompt('bogus', 's', 'u'));
});

test('qwen4 follows the Qwen4 chat template with reasoning effort off', () => {
  // Qwen/Qwen4-35B-A3B tokenizer-compat/chat_template.jinja: a leading system turn names the effort, the
  // caller's system text follows as its own system turn, and with effort off the generation prompt closes
  // the think part at once (<think></think>, no newlines; in Qwen4 the think tags are plain text).
  assert.ok(TEMPLATES.includes('qwen4'));
  assert.equal(
    rawPrompt('qwen4', 'SYS', 'USER', 'Answer: **'),
    '<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n'
      + '<|im_start|>system\nSYS<|im_end|>\n'
      + '<|im_start|>user\nUSER<|im_end|>\n'
      + '<|im_start|>assistant\n<think></think>Answer: **',
  );
});
