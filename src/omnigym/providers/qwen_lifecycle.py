"""Normalize documented empty, unowned cancellation markers without creating a response."""
from copy import deepcopy

COMMON = {"type","event_id","item_id","output_index","content_index","response_id"}
EMPTY = {"response.audio_transcript.done":{"transcript"},
         "response.audio.done":set(), "response.content_part.done":{"part"}}




def is_unbound_empty(message, *, input_items, responses, active):
    if not isinstance(message,dict) or responses or active:
        return False
    kind=message.get("type")
    if kind not in EMPTY or set(message) - (COMMON | EMPTY[kind]):
        return False
    item=message.get("item_id")
    if (not isinstance(item,str) or not item or item in input_items or message.get("response_id") not in (None,"")
            or not isinstance(message.get("event_id"),str) or not message["event_id"]):
        return False
    if any(type(message.get(k)) is not int or message[k] < 0 for k in ("output_index","content_index")):
        return False
    if kind == "response.audio_transcript.done":
        return message.get("transcript") == ""
    if kind == "response.content_part.done":
        p=message.get("part")
        return (isinstance(p,dict) and p.get("type")=="audio" and set(p)<= {"type","text","transcript"}
                and any(k in p for k in ("text","transcript")) and all(p[k]=="" for k in p if k!="type"))
    return True


def bound_items(engine, message):
    """A later accepted native event can bind an original observation, never backdate an answer."""
    if not isinstance(message,dict):
        return {}
    body=message.get("response") if isinstance(message.get("response"),dict) else {}
    direct=message.get("response_id")
    if direct and body.get("id") and direct != body["id"]:
        return {}
    rid=direct or body.get("id")
    ids=set()
    item=message.get("item") if isinstance(message.get("item"),dict) else {}
    for v in (message.get("item_id"), item.get("id")):
        if isinstance(v,str) and v:
            ids.add(v)
    if isinstance(body.get("output"),list):
        ids.update(v["id"] for v in body["output"] if isinstance(v,dict) and v.get("id") and v.get("role")=="assistant")
    bindings={}
    pending=getattr(engine,"qwen_unbound_markers",{})
    for key in ids.intersection(pending):
        owners={k for k,row in engine.responses.items() if key in row["item_ids"]}
        if key in engine.input_item_ids:
            if not owners and not rid:
                bindings[key]=("input",None)
        elif rid in engine.responses and (not owners or owners=={rid}):
            bindings[key]=("assistant",rid)
    return bindings


FIRST = ("response.audio_transcript.done","response.audio.done","response.content_part.done")
ITEM_END = "response.output_item.done"
RESP_END = "response.done"


def unowned(item, *, input_items, responses, active, native_done_ids=(), known_items=()):
    if not isinstance(item,str) or not item or active or item in input_items or item in known_items:
        return False
    for rid,row in responses.items():
        if (rid not in native_done_ids or row.get("done_received_ms") is None or
                row.get("status") not in {"completed","cancelled","canceled","incomplete","failed"} or item in row["item_ids"]):
            return False
    return True


def eligible_marker(event, **ownership):
    return (isinstance(event,dict) and unowned(event.get("item_id"),**ownership)
            and is_unbound_empty(event,input_items=(),responses={},active=()))


def empty_item(item, status, *, final=False):
    if (not isinstance(item,dict) or set(item)!={"id","object","type","status","role","content"} or
            item.get("object")!="realtime.item" or item.get("type")!="message" or item.get("status")!=status or
            item.get("role")!="assistant" or not isinstance(item.get("id"),str) or not item["id"]):
        return None
    expected={"type":"audio","transcript":""} if final else {"type":"audio"}
    if item.get("content") != [expected]:
        return None
    return item["id"]


def empty_tail(event, chain, **ownership):
    if not isinstance(event,dict) or not isinstance(event.get("event_id"),str) or not event["event_id"]:
        return None
    kind=event.get("type")
    if kind==ITEM_END:
        if (set(event)-{"type","event_id","output_index","item","response_id"} or event.get("response_id") not in (None,"")
                or type(event.get("output_index")) is not int or event["output_index"]<0):
            return None
        item=empty_item(event.get("item"),"completed")
        expected=FIRST
        action="item_terminal"
    elif kind==RESP_END:
        if set(event)-{"type","event_id","response","response_id"} or event.get("response_id") not in (None,""):
            return None
        body=event.get("response")
        if (not isinstance(body,dict) or
                set(body)-{"object","id","conversation_id","status","status_details","modalities","voice","output_audio_format","output"}
                or body.get("id") not in (None,"") or body.get("object")!="realtime.response"
                or body.get("status")!="cancelled" or body.get("status_details")!={"type":"cancelled","reason":"turn_detected"}
                or not isinstance(body.get("output"),list) or len(body["output"])!=1):
            return None
        item=empty_item(body["output"][0],"incomplete",final=True)
        expected=(*FIRST,ITEM_END)
        action="cancelled"
    else:
        return None
    if not unowned(item,**ownership):
        return None
    prior=chain.get(item,[])
    if tuple(v["type"] for v in prior)!=expected:
        return None
    if len({v["event_id"] for v in (*prior,event)})!=len(prior)+1:
        return None
    if len({v["output_index"] for v in prior})!=1 or len({v["content_index"] for v in prior[:3]})!=1:
        return None
    if kind==ITEM_END and prior[0]["output_index"]!=event["output_index"]:
        return None
    return item,action


def explicit_items(event):
    typ=event.get("type","")
    item=event.get("item") or {}
    body=event.get("response") or {}
    ids={event.get("item_id"),item.get("id")}
    if not (typ.startswith("response.") or typ.startswith("input_audio_buffer.") or typ.startswith("conversation.item.")):
        return set()
    ids.update(o.get("id") for o in body.get("output",[]) if isinstance(o,dict))
    return {i for i in ids if isinstance(i,str) and i}


def state(e):
    if not hasattr(e,"qwen_turn_chain"):
        e.qwen_turn_chain={}
        e.qwen_native_done=set()
        e.qwen_ever_owned=set()
        e.qwen_unbound_markers={}
    return dict(input_items=e.input_item_ids,responses=e.responses,active=e.active,
                native_done_ids=e.qwen_native_done,known_items=e.qwen_ever_owned)



class EmptyTurnLifecycle:
    """Record unowned empty turn endings without creating a response or advancing playback."""

    async def handle(self, now, message):
        env=state(self)
        if isinstance(message,dict) and (not self.video_start_trigger or self.video_start_trigger.get("event")!=message.get("type")):
            item=message.get("item_id")
            kind=message["type"]
            action="empty_marker" if eligible_marker(message,**env) else None
            if not action:
                tail=empty_tail(message,self.qwen_turn_chain,**env)
                if tail:
                    item,action=tail
            if action:
                self.last_server_ms=now
                self.record("server."+kind,t_ms=now,item_id=item)
                self.record("qwen.unbound_empty_terminal" if action=="empty_marker" else "qwen.unbound_empty_turn_"+action,
                         t_ms=now,item_id=item,source_event=kind,native_event=deepcopy(message),response_id=None,
                         scoreable_response=False)
                self.qwen_turn_chain.setdefault(item,[]).append(deepcopy(message))
                self.qwen_unbound_markers.setdefault(item,[]).append(message["event_id"])
                if action=="cancelled":
                    self.qwen_ever_owned.add(item)
                    self.qwen_turn_chain.pop(item)
                return kind
        result=await super().handle(now, message)
        if isinstance(message,dict):
            for item,(owner,rid) in bound_items(self,message).items():
                previous=self.qwen_unbound_markers.pop(item)
                self.qwen_turn_chain.pop(item,None)
                self.record("qwen.previously_unbound_item_identified",t_ms=now,item_id=item,native_event_id=message.get("event_id"),
                         prior_native_event_ids=previous,owner=owner,response_id=rid,retroactive_scoring=False)
            self.qwen_ever_owned.update(explicit_items(message))
            if message.get("type")==RESP_END:
                rid=message.get("response_id") or (message.get("response") or {}).get("id")
                if rid in self.responses and self.responses[rid].get("done_received_ms") is not None:
                    self.qwen_native_done.add(rid)
        return result
