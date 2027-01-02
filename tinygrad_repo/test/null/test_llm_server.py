import unittest, threading, time, json, socket, re
from unittest.mock import Mock, patch
from tinygrad.llm.model import Transformer, TransformerConfig
from tinygrad.llm.serve import Request, StreamRouter, disconnected, parse_tool_call, DSML

TEST_CONFIG = TransformerConfig(num_blocks=1, dim=64, hidden_dim=128, n_heads=2, n_kv_heads=2,
                           norm_eps=1e-5, vocab_size=100, head_dim=32, rope_theta=10000.0, rope_dim=32, v_head_dim=32, max_context=32)

class TestParseToolCall(unittest.TestCase):
  def test_argument_newlines(self):
    for value in ("", "text", " text ", "\n", "\nfirst\nsecond\n\n", "\r\nfirst\r\nsecond\r\n\r\n"):
      for newline in ("\n", "\r\n"):
        self.assertEqual(parse_tool_call(f"write<arg_key>content</arg_key><arg_value>{newline}{value}{newline}</arg_value>"),
                         ("write", {"content":value}))
        self.assertEqual(parse_tool_call(f"<function=write><parameter=content>{newline}{value}{newline}</parameter></function>"),
                         ("write", {"content":value}))

  def test_json_arguments(self):
    for value in ('"text"', '42', 'true', 'null', '[1, "two"]', '{"nested":{"ok":true}}'):
      for call in (f"read<arg_key>value</arg_key><arg_value>{value}</arg_value>",
                   f"<function=read><parameter=value>{value}</parameter></function>"):
        self.assertEqual(parse_tool_call(call), ("read", {"value":json.loads(value)}))

  def test_glm_multiple_arguments(self):
    for separator in ("", "\n"):
      call = separator.join(("write", "<arg_key>path</arg_key>", "<arg_value>out.txt</arg_value>",
                             "<arg_key>content</arg_key>", "<arg_value>\nhello\n</arg_value>"))
      self.assertEqual(parse_tool_call(call), ("write", {"path":"out.txt", "content":"hello"}))

  def test_glm_no_arguments(self):
    self.assertEqual(parse_tool_call("tools.ping-v1"), ("tools.ping-v1", {}))

  def test_invalid_glm_call(self):
    for call in ("not a call", "read<arg_key>path</arg_key>", "read<arg_key>path</arg_key><arg_value>unfinished",
                 "read<arg_key>path</arg_key><arg_value>a</arg_value>trailing junk"):
      self.assertIsNone(parse_tool_call(call))

  def test_invalid_dsml_call(self):
    # a parameter cut off by the end of generation must not turn into a call without it
    param = f'<{DSML}parameter name="path" string="true">a</{DSML}parameter>'
    for args in (f'<{DSML}parameter name="path" string="true">REA', f'{param}\n<{DSML}parameter name="n" str', f'{param}trailing junk'):
      self.assertIsNone(parse_tool_call(f'name="read">\n{args}'))

class TestDisconnected(unittest.TestCase):
  def setUp(self):
    self.client, self.server = socket.socketpair()
    self.addCleanup(self.client.close)
    self.addCleanup(self.server.close)

  def test_idle(self):
    self.assertFalse(disconnected(self.server))

  def test_client_closed(self):
    self.client.close()
    self.assertTrue(disconnected(self.server))

  def test_server_closed(self):
    self.server.close()
    self.assertTrue(disconnected(self.server))

  def test_peeks(self):
    self.client.send(b"a")
    self.assertFalse(disconnected(self.server))
    self.assertEqual(self.server.recv(1, socket.MSG_DONTWAIT), b"a")

class TestLLMServer(unittest.TestCase):
  """Integration tests using the real OpenAI client."""

  @classmethod
  def setUpClass(cls):
    cls.mock_tok = Mock()
    cls.mock_tok.encode = Mock(return_value=[200, 201, 202])
    cls.mock_tok.decode = Mock(return_value="Hello")
    cls.mock_tok.stream_decoder = Mock(return_value=lambda tid=None: "Hello" if tid is not None else "")
    cls.mock_tok._special_tokens = {}
    cls.mock_tok.preset = "llama3"
    cls.mock_tok.bos_id = 1
    cls.mock_tok.eos_id = 999
    cls.mock_tok.eot_id = None
    cls.mock_tok.is_end = Mock(side_effect=lambda tid: tid in (999,))

    cls.mock_model = Mock()
    cls.mock_model.max_context = 4
    cls.mock_model.generate = Mock(side_effect=lambda ids, **kwargs: iter([300, 301, 999]))
    cls.mock_model.get_start_pos = Mock(return_value=0)

    from tinygrad.llm.cli import FallbackTemplate
    from tinygrad.llm.serve import LLMServer

    cls.server = LLMServer(('127.0.0.1', 0), cls.mock_model, "test-model", cls.mock_tok, FallbackTemplate(cls.mock_tok))
    cls.port = cls.server.server_address[1]
    cls.server_thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
    cls.server_thread.start()
    time.sleep(0.1)

    from openai import OpenAI
    cls.client = OpenAI(base_url=f"http://127.0.0.1:{cls.port}/v1", api_key="test")

  @classmethod
  def tearDownClass(cls):
    cls.server.shutdown()
    cls.server.server_close()

  def test_chat_completion_stream(self):
    stream = self.client.chat.completions.create(
      model="test",
      messages=[{"role": "user", "content": "Hello"}],
      stream=True
    )

    chunks = list(stream)
    self.assertGreater(len(chunks), 0)
    self.assertEqual(chunks[0].choices[0].delta.role, "assistant")
    self.assertEqual(chunks[-1].choices[0].finish_reason, "stop")

  def test_openai_response_structure(self):
    stream = self.client.chat.completions.create(
      model="test-model",
      messages=[{"role": "user", "content": "Test"}],
      stream=True
    )

    for chunk in stream:
      self.assertTrue(chunk.id.startswith("chatcmpl-"))
      self.assertEqual(chunk.object, "chat.completion.chunk")
      self.assertIsNotNone(chunk.choices)
      self.assertIsNotNone(chunk.created)
      self.assertIsInstance(chunk.created, int)
      self.assertEqual(chunk.model, "test-model")

  def test_stream_with_usage(self):
    def generate(ids, **kwargs):
      for token in (300, 301, 999):
        ids.append(token)
        yield token
    with patch.object(self.mock_model, "generate", side_effect=generate), patch.object(self.mock_model, "get_start_pos", return_value=2):
      chunks = list(self.client.chat.completions.create(
        model="test", messages=[{"role": "user", "content": "Hello"}], stream=True, stream_options={"include_usage": True}))
    last_chunk = chunks[-1]
    self.assertEqual(last_chunk.usage.prompt_tokens, 3)
    self.assertEqual(last_chunk.usage.completion_tokens, 2)
    self.assertEqual(last_chunk.usage.total_tokens, 5)
    self.assertEqual(last_chunk.usage.prompt_tokens_details.cached_tokens, 2)

  def test_stream_with_continuous_usage(self):
    with patch.object(self.mock_model, "generate", side_effect=lambda ids, **kwargs: iter([300, 301, 999])):
      chunks = list(self.client.chat.completions.create(model="test", messages=[{"role": "user", "content": "Hello"}],
                                                        stream=True, stream_options={"include_usage": True, "continuous_usage_stats": True}))
    self.assertTrue(all(c.usage is not None for c in chunks))
    self.assertEqual([c.usage.completion_tokens for c in chunks], [0, 1, 2, 2, 2])

  def test_multi_turn_conversation(self):
    stream = self.client.chat.completions.create(
      model="test",
      messages=[
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi!"},
        {"role": "user", "content": "How are you?"}
      ],
      stream=True
    )

    chunks = list(stream)
    self.assertGreater(len(chunks), 0)
    self.assertEqual(chunks[-1].choices[0].finish_reason, "stop")

  def test_text_parts_with_string_template(self):
    import jinja2
    # Qwen3's template concatenates content with strings, so a content array raises TypeError without normalization.
    template = jinja2.Template("{% for m in messages %}{{ '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' }}{% endfor %}")
    with patch.object(self.server, "template", template), patch.object(self.mock_tok, "encode", side_effect=lambda text: [200, 201, 202]):
      response = self.client.chat.completions.create(model="test", messages=[
        {"role":"user", "content":[{"type":"text", "text":"Hello"}, {"type":"text", "text":" world"}]},
        {"role":"assistant", "content":None, "tool_calls":[
          {"id":"call_1", "type":"function", "function":{"name":"read", "arguments":"{}"}}]},
        {"role":"tool", "tool_call_id":"call_1", "content":"result"},
      ], stream=True)
      self.assertEqual(list(response)[-1].choices[0].finish_reason, "stop")
      self.mock_tok.encode.assert_called_with('<|im_start|>user\nHello world<|im_end|>\n'
                                              '<|im_start|>assistant\n<|im_end|>\n<|im_start|>tool\nresult<|im_end|>\n')

  def test_content_is_streamed(self):
    stream = self.client.chat.completions.create(
      model="test",
      messages=[{"role": "user", "content": "Hello"}],
      stream=True
    )

    contents = []
    for chunk in stream:
      if chunk.choices and chunk.choices[0].delta.content:
        contents.append(chunk.choices[0].delta.content)

    self.assertGreater(len(contents), 0)

  def test_interrupted_stream_logs_tokens(self):
    gate, client_disconnected, interrupted = threading.Event(), threading.Event(), threading.Event()
    def slow_generate(ids, **kwargs):
      yield 300
      gate.wait(2)
      yield 301
    def log(s):
      if "total:" in s: interrupted.set()
    with patch.object(self.mock_model, "generate", side_effect=slow_generate), \
         patch("tinygrad.llm.serve.stderr_log", side_effect=log) as log_mock, \
         patch("tinygrad.llm.serve.colored", side_effect=lambda text, color: text) as color:
      req = Request([200, 201, 202], client_disconnected.is_set)
      stream = self.server.RequestHandlerClass.run_model(Mock(server=self.server), req, "test")
      next(stream)
      next(stream)
      client_disconnected.set()
      gate.set()
      self.assertTrue(interrupted.wait(2))
    interrupt = log_mock.call_args.args[0]
    self.assertFalse(interrupt.startswith("\n"))
    self.assertTrue(interrupt.endswith("\n"))
    self.assertIn("gen:", interrupt)
    self.assertIn("out:    1", interrupt)
    self.assertTrue(any(args[0].startswith("total:") and args[1] == "red" for args, _ in color.call_args_list))

  def test_stream_disconnect_closes_source(self):
    from tinygrad.llm.serve import Handler
    source, handler = Mock(), Mock()
    source.__iter__ = Mock(return_value=iter([{}]))
    handler.wfile.write.side_effect = BrokenPipeError
    Handler.stream_json(handler, source)
    source.close.assert_called_once()

  def test_non_streaming(self):
    with patch.object(self.mock_model, "get_start_pos", return_value=2):
      resp = self.client.chat.completions.create(
        model="test-model",
        messages=[{"role": "user", "content": "Hello"}],
        stream=False
      )

    self.assertTrue(resp.id.startswith("chatcmpl-"))
    self.assertEqual(resp.object, "chat.completion")
    self.assertEqual(resp.model, "test-model")
    self.assertIsNotNone(resp.created)
    self.assertEqual(len(resp.choices), 1)
    self.assertEqual(resp.choices[0].message.role, "assistant")
    self.assertIsNotNone(resp.choices[0].message.content)
    self.assertEqual(resp.choices[0].finish_reason, "stop")
    self.assertIsNotNone(resp.usage)
    self.assertIsNotNone(resp.usage.prompt_tokens)
    self.assertIsNotNone(resp.usage.completion_tokens)
    self.assertEqual(resp.usage.prompt_tokens_details.cached_tokens, 2)

  def test_context_length_error(self):
    from openai import BadRequestError
    self.mock_tok.encode.return_value = [200, 201, 202, 203]
    try:
      with self.assertRaises(BadRequestError) as err:
        self.client.chat.completions.create(model="test-model", messages=[{"role":"user", "content":"too long"}])
      self.assertEqual(err.exception.code, "context_length_exceeded")
    finally:
      self.mock_tok.encode.return_value = [200, 201, 202]

  def test_max_tokens_streaming(self):
    self.mock_model.generate = Mock(side_effect=lambda ids, **kwargs: iter([300, 301, 302, 303, 999]))
    stream = self.client.chat.completions.create(
      model="test", messages=[{"role": "user", "content": "Hello"}], stream=True, max_tokens=2
    )
    chunks = list(stream)
    content_chunks = [c for c in chunks if c.choices and c.choices[0].delta.content]
    self.assertEqual(len(content_chunks), 2)
    self.assertEqual(chunks[-1].choices[0].finish_reason, "length")

  def test_max_tokens_non_streaming(self):
    self.mock_model.generate = Mock(side_effect=lambda ids, **kwargs: iter([300, 301, 302, 303, 999]))
    resp = self.client.chat.completions.create(
      model="test", messages=[{"role": "user", "content": "Hello"}], stream=False, max_tokens=2
    )
    self.assertEqual(resp.choices[0].finish_reason, "length")
    self.assertEqual(resp.usage.completion_tokens, 2)

  def test_models_endpoint(self):
    import requests as req
    resp = req.get(f"http://127.0.0.1:{self.port}/v1/models")
    self.assertEqual(resp.status_code, 200)
    data = resp.json()
    self.assertEqual(data["object"], "list")
    self.assertEqual(len(data["data"]), 1)
    self.assertEqual(data["data"][0]["id"], "test-model")
    self.assertEqual(data["data"][0]["object"], "model")

  def test_concurrent_requests(self):
    # the server accepts and tokenizes a second request while the first is generating, but the inference loop runs them one at a time
    gate, generating, encoded, calls = threading.Event(), threading.Event(), threading.Event(), []
    def gated_generate(ids, **kwargs):
      calls.append(ids)
      generating.set()
      if len(calls) == 1: gate.wait(5)
      yield from (300, 999)
    def encode(text):
      if generating.is_set(): encoded.set()
      return [200, 201, 202]
    results: dict[str, str] = {}
    def chat(prompt):
      resp = self.client.chat.completions.create(model="test", messages=[{"role":"user", "content":prompt}])
      results[prompt] = resp.choices[0].message.content
    first, second = (threading.Thread(target=chat, args=(p,)) for p in ("first", "second"))
    with patch.object(self.mock_model, "generate", side_effect=gated_generate), patch.object(self.mock_tok, "encode", side_effect=encode):
      first.start()
      try:
        self.assertTrue(generating.wait(2))
        second.start()
        self.assertTrue(encoded.wait(2))
        self.assertEqual(len(calls), 1)
      finally: gate.set()  # release the shared inference thread even if an assertion above fails, so later tests don't queue behind it
      first.join(5)
      second.join(5)
    self.assertEqual(results, {"first":"Hello", "second":"Hello"})

  def test_client_disconnect_stops_generation(self):
    # once the client's socket closes, generate() must stop at its disconnect check instead of running the model to the end
    client, server = socket.socketpair()
    self.addCleanup(server.close)
    client_closed, tokens_generated = threading.Event(), []
    def generate(ids, **kwargs):
      for token in range(300, 310):
        tokens_generated.append(token)
        yield token
        client_closed.wait(5)
    with patch.object(self.mock_model, "generate", side_effect=generate):
      req = Request([200, 201, 202], lambda: disconnected(server))
      stream = self.server.RequestHandlerClass.run_model(Mock(server=self.server), req, "test")
      next(stream)
      next(stream)
      client.close()
      client_closed.set()
      self.assertIsNone(req.out.get(timeout=2))
    self.assertEqual(tokens_generated, [300, 301])

  def test_disconnected_while_queued(self):
    # a request whose client went away while it was still queued must not reach the model
    req = Request([200, 201, 202], lambda: True)
    with patch.object(self.mock_model, "generate") as generate:
      self.server.waiting.put(req)
      self.assertIsNone(req.out.get(timeout=2))
    generate.assert_not_called()

  def test_model_generation_failure(self):
    from openai import APIError, InternalServerError
    def failing_generate(ids, **kwargs):
      yield 300
      raise RuntimeError("fake generate error")
    client = self.client.with_options(max_retries=0)  # the default client retries 500s, which would just rerun the failure
    with patch.object(self.mock_model, "generate", side_effect=failing_generate):
      # non-streaming: a 500 instead of a 200 with finish_reason "stop"
      with self.assertRaises(InternalServerError):
        client.chat.completions.create(model="test", messages=[{"role":"user","content":"Hello"}])
      # streaming: the client raises on the error chunk instead of returning the partial text
      with self.assertRaises(APIError):
        for _ in client.chat.completions.create(model="test", messages=[{"role":"user","content":"Hello"}], stream=True): pass

  def test_generate_runs_on_serving_thread(self):
    threads = []
    def generate(ids, **kwargs):
      threads.append(threading.current_thread())
      yield from (300, 999)
    with patch.object(self.mock_model, "generate", side_effect=generate):
      self.client.chat.completions.create(model="test-model", messages=[{"role":"user","content":"Hello"}])
    self.assertEqual(threads, [self.server_thread])

class TestLLMToolCalls(unittest.TestCase):
  """Tool calling through the OpenAI-compatible HTTP API."""

  @classmethod
  def setUpClass(cls):
    cls.mock_tok = Mock()
    cls.mock_tok.encode = Mock(return_value=[200, 201, 202])
    cls.mock_tok.decode = Mock(return_value="")
    cls.mock_tok._special_tokens = {}
    cls.mock_tok.preset = "qwen2"
    cls.mock_tok.bos_id, cls.mock_tok.eos_id, cls.mock_tok.eot_id = None, 999, None
    cls.mock_tok.is_end = Mock(return_value=False)

    cls.mock_model = Mock()
    cls.mock_model.max_context = 4
    cls.mock_model.get_start_pos = Mock(return_value=0)

    from tinygrad.llm.serve import LLMServer
    import jinja2
    # .items() matches tool-aware templates and ensures OpenAI JSON argument strings are normalized before rendering the next turn.
    template = jinja2.Template("""{% for m in messages %}{{ m.content or '' }}{% for tc in m.tool_calls or [] %}
      {% for key, value in tc.function.arguments.items() %}{{ key }}={{ value }}{% endfor %}{% endfor %}{% endfor %}""")
    cls.server = LLMServer(('127.0.0.1', 0), cls.mock_model, "tool-model", cls.mock_tok, template)
    cls.port = cls.server.server_address[1]
    cls.server_thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
    cls.server_thread.start()
    time.sleep(0.1)

    from openai import OpenAI
    cls.client = OpenAI(base_url=f"http://127.0.0.1:{cls.port}/v1", api_key="test")

  @classmethod
  def tearDownClass(cls):
    cls.server.shutdown()
    cls.server.server_close()

  def set_output(self, text:str):
    pieces = dict(enumerate(text, 1))
    self.mock_tok.stream_decoder = Mock(return_value=lambda tid=None: pieces[tid] if tid is not None else "")
    self.mock_model.generate = Mock(side_effect=lambda ids, **kwargs: iter(pieces))

  @staticmethod
  def tools():
    return [{"type":"function", "function":{"name":"read", "description":"Read a file",
      "parameters":{"type":"object", "properties":{"path":{"type":"string"}}, "required":["path"]}}}]

  def test_streaming_tool_call(self):
    self.set_output('before<tool_call>{"name":"read","arguments":{"path":"README.md"}}</tool_call>')
    chunks = list(self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"Read README.md"}],
                                                     tools=self.tools(), stream=True))
    self.assertEqual("".join(c.choices[0].delta.content or "" for c in chunks if c.choices), "before")
    calls = [tc for c in chunks if c.choices for tc in c.choices[0].delta.tool_calls or []]
    self.assertEqual(len(calls), 1)
    self.assertEqual(calls[0].function.name, "read")
    self.assertEqual(json.loads(calls[0].function.arguments), {"path":"README.md"})
    self.assertEqual(chunks[-1].choices[0].finish_reason, "tool_calls")

  def test_multiple_xml_tool_calls(self):
    self.set_output("<tool_call><function=read><parameter=path>\"a\"</parameter></function></tool_call>"
                    "<tool_call><function=read><parameter=path>\"b\"</parameter></function></tool_call>")
    response = self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"Read a and b"}],
                                                   tools=self.tools())
    self.assertEqual([json.loads(tc.function.arguments)["path"] for tc in response.choices[0].message.tool_calls], ["a", "b"])
    self.assertEqual(response.choices[0].finish_reason, "tool_calls")

  def test_streaming_glm_tool_calls(self):
    self.set_output("before<tool_call>read<arg_key>path</arg_key><arg_value>a</arg_value></tool_call>"
                    "<tool_call>read\n<arg_key>path</arg_key>\n<arg_value>\nb\n</arg_value>\n</tool_call>")
    chunks = list(self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"Read files"}],
                                                     tools=self.tools(), stream=True))
    self.assertEqual("".join(c.choices[0].delta.content or "" for c in chunks if c.choices), "before")
    calls = [tc for c in chunks if c.choices for tc in c.choices[0].delta.tool_calls or []]
    self.assertEqual([tc.function.name for tc in calls], ["read", "read"])
    self.assertEqual([json.loads(tc.function.arguments) for tc in calls], [{"path":"a"}, {"path":"b"}])
    self.assertEqual([tc.index for tc in calls], [0, 1])
    self.assertEqual(chunks[-1].choices[0].finish_reason, "tool_calls")

  def test_multiline_tool_argument_preserves_trailing_newline(self):
    self.set_output("<tool_call>\n<function=write>\n<parameter=content>\nfirst\nsecond\n\n</parameter>\n"
                    "<parameter=filePath>\nout.txt\n</parameter>\n</function>\n</tool_call>")
    response = self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"Write out.txt"}], tools=self.tools())
    args = json.loads(response.choices[0].message.tool_calls[0].function.arguments)
    self.assertEqual(args, {"content":"first\nsecond\n", "filePath":"out.txt"})

  def test_invalid_tool_call_becomes_content(self):
    self.set_output("<tool_call>not a call</tool_call>")
    response = self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"Hello"}], tools=self.tools())
    self.assertEqual(response.choices[0].message.content, "<tool_call>not a call</tool_call>")
    self.assertIsNone(response.choices[0].message.tool_calls)
    self.assertEqual(response.choices[0].finish_reason, "stop")

  def test_tool_call_in_reasoning_is_not_executed(self):
    self.set_output('<think>draft <tool_call>{"name":"wrong","arguments":{}}</tool_call></think>answer')
    response = self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"Hello"}], tools=self.tools())
    self.assertEqual(response.choices[0].message.content, "answer")
    self.assertIsNone(response.choices[0].message.tool_calls)
    self.assertEqual(response.choices[0].finish_reason, "stop")

  def test_tool_result_round_trip(self):
    self.set_output('<tool_call>{"name":"read","arguments":{"path":"README.md"}}</tool_call>')
    first = self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"Read README.md"}], tools=self.tools())
    call = first.choices[0].message.tool_calls[0]
    self.set_output("done")
    second = self.client.chat.completions.create(model="tool-model", messages=[
      {"role":"user", "content":"Read README.md"},
      {"role":"assistant", "content":None, "tool_calls":[call.model_dump()]},
      {"role":"tool", "tool_call_id":call.id, "content":"file contents"},
    ], tools=self.tools())
    self.assertEqual(second.choices[0].message.content, "done")
    self.assertEqual(second.choices[0].finish_reason, "stop")

  def test_kimi_tool_call(self):
    self.set_output('a </think> b<|close|>think<|sep|><|open|>response<|sep|>c <tool_call>{}</tool_call> d<|close|>response<|sep|>'
      '<|open|>tools<|sep|><|open|>call tool="read" index="1"<|sep|><|open|>argument key="x&quot;y" type="string"<|sep|>\n</tool_call>\n'
      '<|close|>argument<|sep|><|open|>argument key="n" type="number"<|sep|>3<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>')
    with (patch.object(self.mock_tok, "_special_tokens", {"<|close|>": 0}),
          patch.object(self.server.template, "render", return_value='<|open|>message role="assistant"<|sep|><|open|>think<|sep|>')):
      chunks = list(self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"hi"}], tools=self.tools(),
                                                       stream=True))
    self.assertEqual(''.join(getattr(c.choices[0].delta, 'reasoning_content', '') for c in chunks if c.choices), 'a </think> b')
    self.assertEqual(''.join(c.choices[0].delta.content or '' for c in chunks if c.choices), 'c <tool_call>{}</tool_call> d')
    calls = [tc for c in chunks if c.choices for tc in c.choices[0].delta.tool_calls or []]
    self.assertEqual([(tc.function.name, json.loads(tc.function.arguments)) for tc in calls], [('read', {'x"y':'\n</tool_call>\n', 'n':3})])
    self.assertEqual(chunks[-1].choices[0].finish_reason, 'tool_calls')

  def test_dsml_tool_call(self):
    # V3.2 calls the block function_calls, V4.1 calls it calls and puts a space after each DSML token
    for block, dsml in (("function_calls", DSML), ("tool_calls", DSML), ("calls", DSML + " ")):
      with self.subTest(block=block):
        self.set_output(('a\n\n<|DSML|tool_calls>\n<|DSML|invoke name="read">\n<|DSML|parameter name="path" string="true">3</|DSML|parameter>\n'
          '<|DSML|parameter name="n" string="false">3</|DSML|parameter>\n</|DSML|invoke>\n'
          '<|DSML|invoke name="ping">\n</|DSML|invoke>\n</|DSML|tool_calls>').replace('tool_calls', block).replace('|DSML|', dsml))
        with patch.object(self.mock_tok, "_special_tokens", {DSML: 0}):
          chunks = list(self.client.chat.completions.create(model="tool-model", messages=[{"role":"user", "content":"hi"}], tools=self.tools(),
                                                           stream=True))
        self.assertEqual(''.join(c.choices[0].delta.content or '' for c in chunks if c.choices), 'a')
        calls = [tc for c in chunks if c.choices for tc in c.choices[0].delta.tool_calls or []]
        self.assertEqual([(tc.function.name, json.loads(tc.function.arguments)) for tc in calls], [('read', {'path':'3', 'n':3}), ('ping', {})])
        self.assertEqual(chunks[-1].choices[0].finish_reason, 'tool_calls')

class TestTransformerGenerate(unittest.TestCase):
  def test_warmup(self):
    model, calls = Transformer(TEST_CONFIG), []
    def generate(tokens, **kwargs):
      calls.append(tokens)
      yield from (1, 2)
    with patch.object(model, "generate", generate): model.warmup()
    self.assertEqual(calls, [[0], [0]])

  def test_template_starts_reasoning(self):
    router = StreamRouter({}, reasoning=True)
    self.assertEqual(list(router.route("reasoning</think>answer")),
                     [("reasoning_content", "reasoning"), ("content", "answer")])

  def test_inkling_output(self):
    def msg(kind, body, name=''): return f'<|message_model|>{name}<|content_{kind}|>{body}<|end_message|>'
    calls = msg('invoke_tool_json', '{"name":"read","args":{"n":3}}', 'read') + msg('invoke_tool_json', '{"name":"ls","args":{}}', 'ls')
    output = msg('thinking', 'a') + msg('text', 'b') + msg('text', 'c') + msg('thinking', 'd') + msg('text', 'e') + calls
    router = StreamRouter({"<|content_invoke_tool_json|>": 0})
    deltas = [d for ch in output for d in router.route(ch)] + list(router.route("", final=True))
    self.assertEqual(''.join(t for f, t in deltas if f == 'reasoning_content'), 'ad')
    self.assertEqual(''.join(t for f, t in deltas if f == 'content'), 'bce')
    self.assertEqual([parse_tool_call(m.group(1)) for m in re.finditer(router.call, router.buf, re.DOTALL)], [('read', {'n':3}), ('ls', {})])

  def test_muse_glimmer_output(self):
    def msg(to, body): return f'<|start|>assistant to={to}<|message|>{body}<|eom|>'
    def atem(name, params=''): return f'<atem:function_calls>\n<atem:invoke name="{name}">\n{params}</atem:invoke>\n</atem:function_calls>'
    fake = atem('wrong')
    read = atem('read', '<atem:parameter name="path">a.py</atem:parameter>\n<atem:parameter name="n">3</atem:parameter>\n'
                        '<atem:parameter name="a&quot;b">x\ny\n</atem:parameter>\n')
    output = f' to=self<|message|>plan {fake}<|eom|>' + msg('commentary', 'Checking.') + msg('read', read) + msg('ls', atem('ls'))
    router = StreamRouter({"<|eom|>": 0})
    deltas = [d for ch in output for d in router.route(ch)] + list(router.route("", final=True))
    self.assertEqual(''.join(t for f, t in deltas if f == 'reasoning_content'), f'plan {fake}')
    self.assertEqual(''.join(t for f, t in deltas if f == 'content'), 'Checking.')
    self.assertEqual([parse_tool_call(m.group(1)) for m in re.finditer(router.call, router.buf, re.DOTALL)],
                     [('read', {'path':'a.py', 'n':3, 'a"b':'x\ny\n'}), ('ls', {})])
    self.assertIsNone(parse_tool_call(
      '<atem:function_calls><atem:invoke name="read"><atem:parameter name="path">a</atem:invoke></atem:function_calls>'))
    router = StreamRouter({"<|eom|>": 0})
    deltas = [d for ch in ' to=self<|message|>think<|eom|>\n<|start|>assistant to=user<|message|>answer' for d in router.route(ch)]
    deltas += list(router.route("", final=True))
    self.assertEqual((''.join(t for f, t in deltas if f == 'reasoning_content'), ''.join(t for f, t in deltas if f == 'content')),
                     ('think', 'answer'))
    for text in ('plain text', 'hello <atem:function_calls> here', 'use <|message|> as delimiter'):
      router = StreamRouter({"<|eom|>": 0})
      deltas = [d for ch in text for d in router.route(ch)] + list(router.route("", final=True))
      self.assertEqual(''.join(t for f, t in deltas if f == 'content'), text)
    # truncated ATEM call still matches router.call so run_model preserves it as raw content instead of dropping it
    truncated = '<atem:function_calls><atem:invoke name="read"><atem:parameter name="path">a'
    router = StreamRouter({"<|eom|>": 0})
    deltas = [d for ch in f' to=read<|message|>{truncated}' for d in router.route(ch)] + list(router.route("", final=True))
    self.assertEqual((deltas, [m.group(1) for m in re.finditer(router.call, router.buf, re.DOTALL)]), ([], [truncated]))
    self.assertIsNone(parse_tool_call(truncated))

if __name__ == '__main__':
  unittest.main()
