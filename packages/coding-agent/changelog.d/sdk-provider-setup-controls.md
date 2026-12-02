### Added

- SDK `ProviderSetupControls` and the secure-local operations `provider.presets.list`, `provider.preset.add`, `provider.custom.add`, `provider.endpoint.get` and `provider.endpoint.set`: trusted local apps can add provider presets (with a pasted key stored in `agent.db`), add custom OpenAI- or Anthropic-compatible providers, and read or write the endpoint settings of Azure OpenAI, Cloudflare AI Gateway, LiteLLM, LM Studio, Ollama, llama.cpp, vLLM, SGLang, oMLX and Rapid-MLX in `models.yml`. Managed adapters cannot use them.

### Changed

- Provider setup (`gjc setup provider`, `/provider add` and the custom-provider wizard) now accepts a plain-http base URL only for the hosts the runtime treats as loopback: `*.localhost` names are refused, while `localhost.` and IPv4-mapped IPv6 loopback addresses are accepted.
- Provider setup's `/v1/models` discovery probe to a loopback endpoint now connects directly instead of through `HTTP_PROXY`/`HTTPS_PROXY` (which a project `.env` can set), so the API key is never sent to a proxy.
