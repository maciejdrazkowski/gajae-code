// Runs the setup discovery probe in a process whose environment names an HTTP proxy.
import { probeOpenAIModelsList } from "../../src/setup/provider-onboarding";

const result = await probeOpenAIModelsList({ baseUrl: process.argv[2]!, apiKey: "sk-probe-bearer" });
process.stdout.write(JSON.stringify(result.models));
