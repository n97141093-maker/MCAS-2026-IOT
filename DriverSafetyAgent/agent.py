"""Gemini read-only function calling. No camera frames or GPIO control are sent."""
import logging
import time

def local_advice(s):
    if s["level"]>=2 or s["counts"].get("eyes_closed",0):
        return "已出現持續閉眼或分心風險，請在安全地點停車休息；不要操作監控網頁。"
    if s["yawns_window"]>=3:
        return "近期多次打哈欠，請於安全地點停車休息。"
    if not s["face_valid"]:
        return "臉部追蹤目前不可用。系統不能確認安全狀態，請停車後檢查攝影機。"
    return "目前未偵測到高風險事件；這不代表沒有疲勞，請依實際狀況安全休息。"

def analyze(client,model,state,db,question):
    from google.genai import types
    def get_driver_status() -> dict:
        """Read current fatigue status, EAR, MAR and session event counts."""
        s=state.snapshot()
        return {k:s[k] for k in ("simulation","ear","mar","level","reason","counts","face_valid","phone","duration","yawns_window")}

    def get_sensor_data() -> dict:
        """Read current DHT11 temperature in Celsius and relative humidity."""
        s=state.snapshot()
        return {k:s[k] for k in ("temperature","humidity","sensor_status")}

    def get_fatigue_events() -> list[dict]:
        """Read latest 15 stored events in the real monitoring mode."""
        return db.recent(15, state.snapshot()["simulation"])

    # Automatic SDK calling is intentionally limited to three read-only functions.
    called=[]
    def driver_status() -> dict:
        """Get current driver status and fatigue event counts."""
        called.append("driver_status"); return get_driver_status()
    def sensor_data() -> dict:
        """Get vehicle cabin temperature and humidity readings."""
        called.append("sensor_data");return get_sensor_data()
    def fatigue_events() -> dict:
        """Get recent fatigue event history."""
        called.append("fatigue_events");return {"events":get_fatigue_events()}
    response=client.models.generate_content(model=model,contents=question,config=types.GenerateContentConfig(
        system_instruction="你是駕駛疲勞研究原型的分析助手。先呼叫工具取得資料再用繁體中文簡短分析，若資料缺失或即時影像中斷須明確指出；不可診斷、保證安全或建議駕駛中操作設備。疲勞或分心時建議在安全地點停車休息。無法取得資料就明確說明。",
        tools=[driver_status,sensor_data,fatigue_events],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(maximum_remote_calls=5),
        temperature=.2))
    if not called or not response.text:
        raise RuntimeError("No tool calls or no final answer")
    return response.text,called

def agent_loop(state,cfg,db,stop,requests,enable):
    client=None
    if enable and cfg.gemini_key:
        try:
            from google import genai
            from google.genai import types
            client=genai.Client(api_key=cfg.gemini_key,http_options=types.HttpOptions(timeout=15000))
        except Exception:
            logging.exception("Gemini initialization")
    state.update(agent_status="Gemini 待命" if client else "本地規則（無 API 呼叫）")
    last=0
    try:
        while not stop.is_set():
            if not requests.wait(.5): continue
            requests.clear()
            delay=15-(time.monotonic()-last)
            if delay>0 and stop.wait(delay):break
            last=time.monotonic()
            if client:
                try:
                    state.update(agent_status="Gemini 分析中")
                    advice,called=analyze(client,cfg.gemini_model,state,db,"依即時狀態、環境及事件紀錄分析疲勞風險。")
                    state.update(agent_text=advice,agent_status="Gemini 完成 · "+", ".join(called))
                    continue
                except Exception:
                    logging.warning("Gemini failed; using local fallback")
                    state.update(agent_status="Gemini 不可用，使用本地規則",agent_text=local_advice(state.snapshot()))
            else:
                state.update(agent_status="本地規則分析（非 Gemini）",agent_text=local_advice(state.snapshot()))
    finally:
        if client: client.close()
