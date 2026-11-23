s = open("src/stt_benchmark/services.py").read()
factory = '''

def create_reson8_rumble_2_flash() -> FrameProcessor:
    """Reson8 Rumble-2-Flash served by our own engine behind an OpenAI-Realtime-compatible WebSocket."""
    import os
    from pipecat.services.openai.stt import OpenAIRealtimeSTTService

    return OpenAIRealtimeSTTService(
        api_key="local",
        base_url=os.getenv("RESON8_WS_URL", "ws://127.0.0.1:8765/v1/realtime"),
        settings=OpenAIRealtimeSTTService.Settings(
            model="rumble-2-flash",
            language=Language.EN,
        ),
    )
'''
anchor = "\n\ndef create_openai_realtime() -> FrameProcessor:"
assert anchor in s and "create_reson8_rumble_2_flash" not in s
s = s.replace(anchor, factory + anchor, 1)
entry = '''    "reson8_rumble_2_flash": ServiceDefinition(
        factory=create_reson8_rumble_2_flash,
        vendor="Reson8",
        model_label="rumble-2-flash",
        required_env_vars=[],
    ),
'''
anchor2 = '    "openai_realtime": ServiceDefinition('
assert anchor2 in s
s = s.replace(anchor2, entry + anchor2, 1)
open("src/stt_benchmark/services.py", "w").write(s)
m = open("src/stt_benchmark/models.py").read()
a3 = '    OPENAI_REALTIME = "openai_realtime"'
assert a3 in m
m = m.replace(a3, a3 + '\n    RESON8_RUMBLE_2_FLASH = "reson8_rumble_2_flash"', 1)
open("src/stt_benchmark/models.py", "w").write(m)
print("service added")
