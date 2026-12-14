"""The adaptation loop.

One iteration: build the request from the ledger, obtain a reply, validate it, load the submitted weights,
evaluate them once, and append the new point to the ledger. Every valid submission becomes the next state,
whether its loss is lower, equal, or higher. An invalid reply leaves the state unchanged and uses no
evaluation; the next request then carries the next reply number and seed.

    python loop.py --url URL --model MODEL --target A --seed 231 --history ledger --updates 20 --out DIR

sends the requests to an OpenAI-compatible chat-completions endpoint (key in the environment variable
CONTROLLER_API_KEY) and writes one line per reply to DIR/replies.jsonl together with every request and response.
"""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import urllib.request

import torch

import interface
from network import Evaluator, SCHEMA, fixed_data, unflatten

HISTORIES = ("ledger", "ledger+5")


def run(send, model, target, seed, *, history="ledger", updates=1400, variant="full", reasoning=True,
        second_controller=None, first_response=None, max_replies=None, data=None, on_reply=None):
    """Run one trajectory and return its record, one entry per reply.

    send(request) -> response    obtains a chat-completion response for a request body
    history                      "ledger" or "ledger+5"
    variant                      "full" or one of the reduced interfaces of Section 7.2
    reasoning                    False for the reasoning-off runs of Section 7.1
    second_controller            None, or a function (request, decision) -> request applied last
                                 (see interface.for_second_controller)
    first_response               the first reply of the paired Ledger trajectory; the two history conditions of
                                 a start share their first request and reply
    """
    if history not in HISTORIES:
        raise ValueError("Unknown history condition: " + str(history))
    data = data if data is not None else fixed_data()
    evaluator = Evaluator(target, data)
    evaluator.install(unflatten(data[f"init_{seed}"]))
    current = interface.point(evaluator.parameters(), evaluator.loss(), SCHEMA)
    past, recent, record, decision = [], deque(maxlen=interface.RECENT_EXCHANGES), [], 0

    while len(past) < updates and (max_replies is None or decision < max_replies):
        base = interface.ledger_request(model, seed, decision, current, past)
        base = interface.reduced_interface(base, variant)
        if not reasoning:
            base = interface.reasoning_off(base)
        request = interface.with_recent_exchanges(base, recent) if history == "ledger+5" else base
        if second_controller is not None:
            request = second_controller(request, decision)
        response = first_response if decision == 0 and first_response is not None else send(request)

        choice = response["choices"][0]                     # a malformed envelope is a transport error
        if not reasoning and (choice["message"].get("reasoning_content") or choice["message"].get("reasoning")):
            raise RuntimeError("A reasoning-off reply contains reasoning text")
        entry = {"reply": decision + 1, "valid": False, "error": None, "loss_before": current["loss"],
                 "finish_reason": choice.get("finish_reason"), "usage": response.get("usage")}
        try:
            weights = interface.submitted_weights(response, request["model"], SCHEMA)
        except interface.INVALID_REPLY as error:
            weights = None
            entry["error"] = str(error)
        if weights is not None:
            evaluator.install(weights)                       # the executor's only operations:
            loss = evaluator.loss()                          # load the submitted weights and evaluate them
            past.append(current)
            current = interface.point(evaluator.parameters(), loss, SCHEMA)
            entry["valid"] = True
        entry.update(loss_after=current["loss"], parameters=current["parameters"])
        recent.append(interface.exchange(base, response, entry["valid"], current))
        record.append(entry)
        if on_reply is not None:
            on_reply(entry, request, response)
        decision += 1
    return record


def chat_completions(url, key=None, timeout=None):
    """A send function for an OpenAI-compatible endpoint. A transport error is raised; nothing is retried."""
    def send(request):
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = "Bearer " + key
        call = urllib.request.Request(url, data=json.dumps(request).encode(), headers=headers)
        with urllib.request.urlopen(call, timeout=timeout) as reply:
            return json.load(reply)
    return send


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--target", choices="ABC", required=True)
    parser.add_argument("--seed", type=int, choices=[42, 231, 232, 233, 234, 235], required=True)
    parser.add_argument("--history", choices=HISTORIES, default="ledger")
    parser.add_argument("--variant", choices=interface.VARIANTS, default="full")
    parser.add_argument("--no-reasoning", action="store_true")
    parser.add_argument("--second-controller", action="store_true",
                        help="send the request fields of the second controller (history-first after the first request)")
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument("--max-replies", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)

    def save(entry, request, response):
        stem = args.out / f"{entry['reply']:06d}"
        Path(str(stem) + "_request.json").write_text(json.dumps(request))
        Path(str(stem) + "_response.json").write_text(json.dumps(response))
        with (args.out / "replies.jsonl").open("a") as stream:
            stream.write(json.dumps(entry) + "\n")
        print(entry["reply"], "valid" if entry["valid"] else "invalid", entry["loss_after"], flush=True)

    mapping = None
    if args.second_controller:
        def mapping(request, decision):
            return interface.for_second_controller(request, args.model, reasoning=not args.no_reasoning,
                                                   history_first=decision > 0)
    run(chat_completions(args.url, os.environ.get("CONTROLLER_API_KEY")), args.model, args.target, args.seed,
        history=args.history, updates=args.updates, variant=args.variant, reasoning=not args.no_reasoning,
        second_controller=mapping, max_replies=args.max_replies, on_reply=save)
