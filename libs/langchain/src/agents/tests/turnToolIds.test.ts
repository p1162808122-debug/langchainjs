import { describe, expect, it, vi } from "vitest";
import { z } from "zod";
import { AIMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { createAgent, createMiddleware } from "../index.js";
import { FakeToolCallingModel } from "./utils.js";

describe("tool results across turns", () => {
  it.each(["v1", "v2"] as const)(
    "executes a new call with a reused id in %s",
    async (version) => {
      const execute = vi.fn(async ({ text }: { text: string }) => text);
      const echo = tool(execute, {
        name: "echo",
        description: "Echo input",
        schema: z.object({ text: z.string() }),
      });
      const model = new FakeToolCallingModel({
        toolCalls: [
          [{ name: "echo", args: { text: "first" }, id: "call_1" }],
          [{ name: "echo", args: { text: "second" }, id: "call_1" }],
          [],
        ],
      });
      const agent = createAgent({
        model,
        tools: [echo],
        version,
        middleware: [
          createMiddleware({ name: "Observer", afterModel: () => undefined }),
        ],
      });
      const result = await agent.invoke({ messages: [new HumanMessage("go")] });
      expect(execute).toHaveBeenCalledTimes(2);
      expect(
        result.messages.filter(ToolMessage.isInstance).map((m) => m.content)
      ).toEqual(["first", "second"]);
    }
  );

  it.each(["v1", "v2"] as const)(
    "only skips results supplied for the current turn in %s",
    async (version) => {
      const execute = vi.fn(async ({ text }: { text: string }) => text);
      const echo = tool(execute, {
        name: "echo",
        description: "Echo input",
        schema: z.object({ text: z.string() }),
      });
      const model = new FakeToolCallingModel({
        toolCalls: [
          [{ name: "echo", args: { text: "first" }, id: "call_1" }],
          [
            { name: "echo", args: { text: "second" }, id: "call_1" },
            { name: "echo", args: { text: "blocked" }, id: "call_2" },
          ],
          [],
        ],
      });
      const filter = createMiddleware({
        name: "Filter",
        afterModel: (state) => {
          const last = state.messages.at(-1);
          if (
            AIMessage.isInstance(last) &&
            last.tool_calls?.some((call) => call.id === "call_2")
          ) {
            return {
              messages: [
                new ToolMessage({ content: "blocked", tool_call_id: "call_2" }),
              ],
            };
          }
          return undefined;
        },
      });
      const agent = createAgent({
        model,
        tools: [echo],
        version,
        middleware: [filter],
      });
      const result = await agent.invoke({ messages: [new HumanMessage("go")] });
      expect(execute.mock.calls.map(([input]) => input.text)).toEqual([
        "first",
        "second",
      ]);
      expect(result.messages.filter(ToolMessage.isInstance)).toHaveLength(3);
    }
  );
});
