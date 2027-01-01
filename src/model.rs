use plugin_toolkit::anyhow::{anyhow, Context, Result};
use plugin_toolkit::contract::model_backend::{
    CatalogQuery, ChatReply, ChatStop, ModelBackendProvider, ModelOffer, PromptMessage,
    PromptRequest, TaskKind,
};
use plugin_toolkit::contract::{BoxFuture, ToolCall};
use plugin_toolkit::prelude::orca;
use plugin_toolkit::serde_json::{self, json, Value};

use crate::api::OllamaModel;
use crate::instance;
use crate::PROVIDER;

const CONTEXT_WINDOW: usize = 8192;
const RANK: u8 = 5;

#[derive(Debug, Clone, Copy, Default)]
pub struct OllamaModels;

#[orca::object(deserialize_only, no_schema, no_clone, rename_all = "snake_case")]
pub struct Completion {
    #[orca(default)]
    choices: Vec<Choice>,
    #[orca(default)]
    usage: Usage,
}

#[orca::object(deserialize_only, no_schema, no_clone, rename_all = "snake_case")]
struct Choice {
    message: Message,
    #[orca(default)]
    finish_reason: Option<String>,
}

#[orca::object(deserialize_only, no_schema, no_clone, rename_all = "snake_case")]
struct Message {
    #[orca(default)]
    content: Option<String>,
    #[orca(default)]
    tool_calls: Vec<WireToolCall>,
}

#[orca::object(deserialize_only, no_schema, no_clone, rename_all = "snake_case")]
struct WireToolCall {
    id: String,
    function: WireFunction,
}

#[orca::object(deserialize_only, no_schema, no_clone, rename_all = "snake_case")]
struct WireFunction {
    name: String,
    #[orca(default)]
    arguments: String,
}

#[orca::object(deserialize_only, no_schema, no_clone, default, rename_all = "snake_case")]
struct Usage {
    #[orca(default)]
    prompt_tokens: u32,
    #[orca(default)]
    completion_tokens: u32,
}

pub fn offer_id(instance: &str, model: &str) -> String {
    format!("{instance}/{model}")
}

pub fn split_id(id: &str) -> Result<(&str, &str)> {
    id.split_once('/')
        .filter(|(i, m)| !i.is_empty() && !m.is_empty())
        .ok_or_else(|| anyhow!("model `{id}` is not `<instance>/<model>`"))
}

pub fn offers(instance: &str, models: Vec<OllamaModel>) -> Vec<ModelOffer> {
    models
        .into_iter()
        .map(|m| ModelOffer {
            id: offer_id(instance, &m.id),
            supports_tools: true,
            is_reasoning: false,
            context_window: CONTEXT_WINDOW,
            preferred_tasks: vec![TaskKind::Chat],
            rank: RANK,
        })
        .collect()
}

fn wire_messages(request: &PromptRequest) -> Vec<Value> {
    let mut out = vec![json!({"role": "system", "content": request.system})];
    for message in &request.messages {
        match message {
            PromptMessage::User { content } => {
                out.push(json!({"role": "user", "content": content}))
            }
            PromptMessage::Assistant { text, tool_calls } => {
                let calls: Vec<Value> = tool_calls
                    .iter()
                    .map(|c| {
                        json!({
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": c.input.to_string()},
                        })
                    })
                    .collect();
                out.push(json!({"role": "assistant", "content": text, "tool_calls": calls}));
            }
            PromptMessage::ToolResults { results } => out.extend(results.iter().map(|r| {
                json!({"role": "tool", "tool_call_id": r.tool_use_id, "content": r.content})
            })),
        }
    }
    out
}

pub fn wire_request(model: &str, request: &PromptRequest) -> Value {
    let mut body = json!({
        "model": model,
        "messages": wire_messages(request),
        "stream": false,
    });
    if !request.tools.is_empty() {
        body["tools"] = request
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.input_schema},
                })
            })
            .collect();
    }
    body
}

pub fn reply(completion: Completion) -> Result<ChatReply> {
    let choice = completion
        .choices
        .into_iter()
        .next()
        .context("ollama returned no choices")?;
    let tool_calls: Vec<ToolCall> = choice
        .message
        .tool_calls
        .into_iter()
        .map(|c| ToolCall {
            id: c.id,
            name: c.function.name,
            input: serde_json::from_str(&c.function.arguments).unwrap_or(Value::Null),
        })
        .collect();
    let stop = match choice.finish_reason.as_deref() {
        Some("length") => ChatStop::MaxTokens,
        _ if !tool_calls.is_empty() => ChatStop::ToolUse,
        _ => ChatStop::EndTurn,
    };
    Ok(ChatReply {
        text: choice.message.content.unwrap_or_default(),
        tool_calls,
        input_tokens: completion.usage.prompt_tokens,
        output_tokens: completion.usage.completion_tokens,
        stop,
    })
}

async fn catalog() -> Result<Vec<ModelOffer>> {
    let mut out = Vec::new();
    for inst in instance::enabled()? {
        let connected = instance::connect(&inst)?;
        let models = connected
            .client
            .models()
            .await
            .with_context(|| format!("instance `{}`", connected.name))?;
        out.extend(offers(&connected.name, models));
    }
    Ok(out)
}

async fn chat(request: PromptRequest) -> Result<ChatReply> {
    let (name, model) = split_id(&request.model)?;
    let connected = instance::named(name)?;
    reply(
        connected
            .client
            .chat_completion(&wire_request(model, &request))
            .await?,
    )
}

impl ModelBackendProvider for OllamaModels {
    fn name(&self) -> &str {
        PROVIDER
    }

    fn catalog(&self, _query: CatalogQuery) -> BoxFuture<'_, Result<Vec<ModelOffer>>> {
        Box::pin(catalog())
    }

    fn chat(&self, request: PromptRequest) -> BoxFuture<'_, Result<ChatReply>> {
        Box::pin(chat(request))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plugin_toolkit::contract::ToolResult;

    fn completion(body: Value) -> Completion {
        serde_json::from_value(body).unwrap()
    }

    #[test]
    fn ids_round_trip_through_instance_and_model() {
        let id = offer_id("gpu", "hf.co/org/m:q4");
        assert_eq!(split_id(&id).unwrap(), ("gpu", "hf.co/org/m:q4"));
        assert!(split_id("bare").is_err());
        assert!(split_id("/m").is_err());
    }

    #[test]
    fn offers_name_each_model_by_instance() {
        let model = OllamaModel {
            id: "llama3.1:8b".into(),
            size: 1,
            modified: String::new(),
            family: None,
            parameter_size: None,
            quantization: None,
        };
        let got = offers("a", vec![model]);
        assert_eq!(got[0].id, "a/llama3.1:8b");
        assert!(got[0].supports_tools);
    }

    #[test]
    fn maps_text_reply() {
        let r = reply(completion(json!({
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        })))
        .unwrap();
        assert_eq!(r.text, "hi");
        assert_eq!(r.stop, ChatStop::EndTurn);
        assert_eq!((r.input_tokens, r.output_tokens), (3, 1));
    }

    #[test]
    fn maps_tool_calls_and_length_stop() {
        let r = reply(completion(json!({
            "choices": [{"message": {"tool_calls": [{"id": "t1", "function": {"name": "f", "arguments": "{\"a\":1}"}}]}, "finish_reason": "tool_calls"}],
        })))
        .unwrap();
        assert_eq!(r.stop, ChatStop::ToolUse);
        assert_eq!(r.tool_calls[0].input, json!({"a": 1}));
        let r = reply(completion(json!({
            "choices": [{"message": {"content": "x"}, "finish_reason": "length"}],
        })))
        .unwrap();
        assert_eq!(r.stop, ChatStop::MaxTokens);
        assert!(reply(completion(json!({"choices": []}))).is_err());
    }

    #[test]
    fn wires_the_bare_model_and_tool_results() {
        let request = PromptRequest {
            model: "gpu/m".into(),
            api_key: None,
            system: "s".into(),
            messages: vec![
                PromptMessage::User {
                    content: "q".into(),
                },
                PromptMessage::ToolResults {
                    results: vec![ToolResult {
                        tool_use_id: "t1".into(),
                        content: "ok".into(),
                        is_error: false,
                    }],
                },
            ],
            tools: Vec::new(),
        };
        let body = wire_request("m", &request);
        assert_eq!(body["model"], "m");
        assert_eq!(body["stream"], false);
        assert!(body.get("tools").is_none());
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][2]["role"], "tool");
        assert_eq!(body["messages"][2]["tool_call_id"], "t1");
    }
}
