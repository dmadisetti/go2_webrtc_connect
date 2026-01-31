"""
Dog Agent Notebook - Voice + Manual control for Unitree Go2 robot

A marimo notebook for controlling the Go2 robot via WebRTC.
Includes voice agent integration with OpenAI TTS/STT.

Configuration via .env file:
    GO2_SERIAL_NUMBER=<serial>  # For LocalSTA with serial
    GO2_ROBOT_IP=<ip>           # For LocalSTA with IP
    OPENAI_API_KEY=<key>        # For voice agent

Run with: uvx marimo edit go2_notebook.py
"""

import marimo

__generated_with = "0.19.7"
app = marimo.App(width="columns")

with app.setup:
    import marimo as mo
    import asyncio
    import base64
    import io
    import wave
    import os
    import cv2
    import numpy as np
    import anywidget
    import traitlets
    import weave
    from dotenv import load_dotenv
    from go2_webrtc_driver.webrtc_driver import (
        Go2WebRTCConnection,
        WebRTCConnectionMethod,
    )
    from go2_webrtc_driver.constants import RTC_TOPIC, SPORT_CMD

    # Load environment variables
    # load_dotenv()

    # Initialize Weave for tracing
    weave.init(project_name="go2-notebook")


@app.class_definition
class Go2VideoWidget(anywidget.AnyWidget):
    """Widget to display live video from Go2 robot camera."""

    _esm = """
    function render({ model, el }) {
        const container = document.createElement("div");
        container.style.textAlign = "center";

        const img = document.createElement("img");
        img.style.maxWidth = "100%";
        img.style.border = "1px solid #ccc";
        img.style.borderRadius = "4px";
        img.src = model.get("src") || "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7";

        const status = document.createElement("div");
        status.style.marginTop = "8px";
        status.style.color = "#666";
        status.textContent = "Waiting for video...";

        container.appendChild(img);
        container.appendChild(status);
        el.appendChild(container);

        model.on("change:src", () => {
            const src = model.get("src");
            if (src) {
                img.src = src;
                status.textContent = "Live";
                status.style.color = "#22c55e";
            }
        });
    }
    export default { render };
    """
    src = traitlets.Unicode("").tag(sync=True)
    frame = traitlets.Any(None)


@app.class_definition
class Go2Controller:
    """Controller for Go2 robot connection and commands."""

    # Class-level shared connection
    _shared_conn = None
    _shared_loop = None
    _connected = False

    def __init__(self, widget):
        self.widget = widget

    @classmethod
    def get_connection(cls):
        """Get the shared robot connection."""
        return cls._shared_conn

    @classmethod
    def get_loop(cls):
        """Get the shared event loop."""
        return cls._shared_loop

    @classmethod
    def is_connected(cls):
        """Check if robot is connected."""
        return cls._connected

    def _create_connection(self):
        """Create WebRTC connection based on environment config."""
        serial = os.getenv("GO2_SERIAL_NUMBER")
        ip = os.getenv("GO2_ROBOT_IP")

        if serial:
            print(f"Connecting via LocalSTA with serial: {serial}")
            return Go2WebRTCConnection(WebRTCConnectionMethod.LocalSTA, serialNumber=serial)
        elif ip:
            print(f"Connecting via LocalSTA with IP: {ip}")
            return Go2WebRTCConnection(WebRTCConnectionMethod.LocalSTA, ip=ip)
        else:
            print("Connecting via LocalAP (no serial/IP configured)")
            return Go2WebRTCConnection(WebRTCConnectionMethod.LocalAP)

    def start(self):
        """Start connection in mo.Thread - automatically cleans up on cell re-run."""

        def run_video_loop():
            thread = mo.current_thread()

            # Create asyncio loop for WebRTC
            Go2Controller._shared_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(Go2Controller._shared_loop)

            async def main():
                try:
                    # Connect to robot
                    Go2Controller._shared_conn = self._create_connection()
                    await Go2Controller._shared_conn.connect()
                    Go2Controller._connected = True
                    Go2Controller._shared_conn.video.switchVideoChannel(True)

                    # Frame receiving callback
                    async def recv_frames(track):
                        while not thread.should_exit:
                            try:
                                frame = await track.recv()
                                img = frame.to_ndarray(format="bgr24")
                                self.widget.frame = img
                                # Update widget with base64 JPEG
                                _, buf = cv2.imencode(
                                    ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80]
                                )
                                self.widget.src = f"data:image/jpeg;base64,{base64.b64encode(buf).decode()}"
                            except Exception:
                                break

                    Go2Controller._shared_conn.video.add_track_callback(recv_frames)

                    # Keep running until should_exit
                    while not thread.should_exit:
                        await asyncio.sleep(0.1)

                except Exception as e:
                    print(f"Connection error: {e}")
                finally:
                    # Cleanup
                    if Go2Controller._shared_conn and Go2Controller._connected:
                        try:
                            await Go2Controller._shared_conn.disconnect()
                        except Exception:
                            pass
                    Go2Controller._connected = False
                    Go2Controller._shared_conn = None
                    Go2Controller._shared_loop = None

            Go2Controller._shared_loop.run_until_complete(main())
            Go2Controller._shared_loop.close()

        mo.Thread(target=run_video_loop).start()

    def send_command(self, api_id, parameter=None):
        """Send SPORT_CMD to the robot via the asyncio loop."""
        if Go2Controller._shared_conn and Go2Controller._shared_loop and Go2Controller._connected:

            async def _send():
                try:
                    payload = {"api_id": api_id}
                    if parameter is not None:
                        payload["parameter"] = parameter
                    await Go2Controller._shared_conn.datachannel.pub_sub.publish_request_new(
                        RTC_TOPIC["SPORT_MOD"], payload
                    )
                except Exception as e:
                    print(f"Command error: {e}")

            asyncio.run_coroutine_threadsafe(_send(), Go2Controller._shared_loop)

    def move(self, x=0.0, y=0.0, z=0.0):
        """Move the robot with velocity (x: forward/back, y: strafe, z: rotation)."""
        from go2_webrtc_driver.constants import SPORT_CMD

        self.send_command(SPORT_CMD["Move"], {"x": x, "y": y, "z": z})

    def switch_mode(self, mode: str):
        """Switch robot mode ('ai' or 'normal')."""
        if Go2Controller._shared_conn and Go2Controller._shared_loop and Go2Controller._connected:

            async def _switch():
                try:
                    await Go2Controller._shared_conn.datachannel.pub_sub.publish_request_new(
                        RTC_TOPIC["MOTION_SWITCHER"],
                        {"api_id": 1002, "parameter": {"name": mode}}
                    )
                    print(f"Switched to {mode} mode")
                except Exception as e:
                    print(f"Mode switch error: {e}")

            asyncio.run_coroutine_threadsafe(_switch(), Go2Controller._shared_loop)


@app.cell
def _():
    # Create the video widget instance
    video_widget = Go2VideoWidget()
    return (video_widget,)


@app.cell
def _(video_widget):
    # Create controller and start connection
    controller = Go2Controller(video_widget)
    controller.start()
    return (controller,)


@app.cell
def _(video_widget):
    mo.md("## Dog Agent Notebook - Go2 Robot Control")
    video_widget
    return


@app.cell
def _(controller):
    # Basic controls
    stand_up_btn = mo.ui.button(
        label="Stand Up",
        on_click=lambda _: controller.send_command(SPORT_CMD["StandUp"]),
    )
    stand_down_btn = mo.ui.button(
        label="Stand Down",
        on_click=lambda _: controller.send_command(SPORT_CMD["StandDown"]),
    )
    sit_btn = mo.ui.button(
        label="Sit", on_click=lambda _: controller.send_command(SPORT_CMD["Sit"])
    )
    damp_btn = mo.ui.button(
        label="Damp", on_click=lambda _: controller.send_command(SPORT_CMD["Damp"])
    )
    recovery_btn = mo.ui.button(
        label="Recovery",
        on_click=lambda _: controller.send_command(SPORT_CMD["RecoveryStand"]),
    )
    balance_btn = mo.ui.button(
        label="Balance",
        on_click=lambda _: controller.send_command(SPORT_CMD["BalanceStand"]),
    )

    mo.md("### Basic Controls")
    mo.hstack(
        [stand_up_btn, stand_down_btn, sit_btn, damp_btn, recovery_btn, balance_btn],
        justify="start",
    )
    return


@app.cell
def _(controller):
    # Mode switching controls
    ai_mode_btn = mo.ui.button(
        label="AI Mode",
        on_click=lambda _: controller.switch_mode("ai"),
    )
    normal_mode_btn = mo.ui.button(
        label="Normal Mode",
        on_click=lambda _: controller.switch_mode("normal"),
    )

    mo.md("### Mode Switching")
    mo.hstack([ai_mode_btn, normal_mode_btn], justify="start")
    return


@app.cell
def _(controller):
    # Movement controls
    forward_btn = mo.ui.button(
        label="Forward", on_click=lambda _: controller.move(x=0.5, y=0, z=0)
    )
    backward_btn = mo.ui.button(
        label="Backward", on_click=lambda _: controller.move(x=-0.5, y=0, z=0)
    )
    left_btn = mo.ui.button(
        label="Left", on_click=lambda _: controller.move(x=0, y=0.3, z=0)
    )
    right_btn = mo.ui.button(
        label="Right", on_click=lambda _: controller.move(x=0, y=-0.3, z=0)
    )
    rotate_left_btn = mo.ui.button(
        label="Rotate L", on_click=lambda _: controller.move(x=0, y=0, z=0.5)
    )
    rotate_right_btn = mo.ui.button(
        label="Rotate R", on_click=lambda _: controller.move(x=0, y=0, z=-0.5)
    )
    stop_btn = mo.ui.button(
        label="STOP", on_click=lambda _: controller.send_command(SPORT_CMD["StopMove"])
    )

    mo.md("### Movement")
    mo.vstack(
        [
            mo.hstack([mo.md(""), forward_btn, mo.md("")], justify="center"),
            mo.hstack([left_btn, stop_btn, right_btn], justify="center"),
            mo.hstack(
                [rotate_left_btn, backward_btn, rotate_right_btn], justify="center"
            ),
        ]
    )
    return


@app.cell
def _(controller):
    # Trick buttons
    hello_btn = mo.ui.button(
        label="Hello", on_click=lambda _: controller.send_command(SPORT_CMD["Hello"])
    )
    stretch_btn = mo.ui.button(
        label="Stretch",
        on_click=lambda _: controller.send_command(SPORT_CMD["Stretch"]),
    )
    dance1_btn = mo.ui.button(
        label="Dance 1", on_click=lambda _: controller.send_command(SPORT_CMD["Dance1"])
    )
    dance2_btn = mo.ui.button(
        label="Dance 2", on_click=lambda _: controller.send_command(SPORT_CMD["Dance2"])
    )
    wiggle_btn = mo.ui.button(
        label="Wiggle",
        on_click=lambda _: controller.send_command(SPORT_CMD["WiggleHips"]),
    )
    wallow_btn = mo.ui.button(
        label="Wallow", on_click=lambda _: controller.send_command(SPORT_CMD["Wallow"])
    )
    finger_heart_btn = mo.ui.button(
        label="Finger Heart",
        on_click=lambda _: controller.send_command(SPORT_CMD["FingerHeart"]),
    )

    mo.md("### Tricks")
    mo.hstack(
        [hello_btn, stretch_btn, dance1_btn, dance2_btn, wiggle_btn, wallow_btn, finger_heart_btn],
        justify="start",
    )
    return


@app.cell
def _(video_widget):
    # Access the numpy array for analysis
    mo.md("### Frame Data")

    frame = video_widget.frame
    if frame is not None:
        mo.md(f"""
        **Frame Info:**
        - Shape: `{frame.shape}`
        - Dtype: `{frame.dtype}`
        - Size: `{frame.size}` pixels
        - Memory: `{frame.nbytes / 1024:.1f}` KB
        """)
    else:
        mo.md("_No frame captured yet_")

    # Export frame for use in other cells
    frame
    return


@app.cell(column=1)
def _():
    mo.md("""
    ---
    ## Voice Agent

    The voice agent lets you control the robot with natural language.
    It starts automatically and will be available at http://localhost:7860
    """)
    return


@app.cell
def _():
    import logging

    voice_agent_status, set_voice_agent_status = mo.state("stopped")

    def get_robot_commands():
        """Get robot command functions that dynamically use the shared connection."""

        @weave.op()
        async def check_robot_status():
            if Go2Controller.is_connected():
                return "Robot is connected and ready for commands! Woof woof!"
            return "Robot is not connected right now. I can still chat with you though!"

        @weave.op()
        async def dog_hello():
            conn = Go2Controller.get_connection()
            if not conn:
                return "Robot is not connected."
            try:
                await conn.datachannel.pub_sub.publish_request_new(
                    RTC_TOPIC["SPORT_MOD"], {"api_id": SPORT_CMD["Hello"]}
                )
                return "Performing hello greeting!"
            except Exception as e:
                return f"Failed: {e}"

        @weave.op()
        async def dog_sit():
            conn = Go2Controller.get_connection()
            if not conn:
                return "Robot is not connected."
            try:
                await conn.datachannel.pub_sub.publish_request_new(
                    RTC_TOPIC["SPORT_MOD"], {"api_id": SPORT_CMD["Sit"]}
                )
                return "Sitting down!"
            except Exception as e:
                return f"Failed: {e}"

        @weave.op()
        async def dog_stand():
            conn = Go2Controller.get_connection()
            if not conn:
                return "Robot is not connected."
            try:
                await conn.datachannel.pub_sub.publish_request_new(
                    RTC_TOPIC["SPORT_MOD"], {"api_id": SPORT_CMD["StandUp"]}
                )
                return "Standing up!"
            except Exception as e:
                return f"Failed: {e}"

        @weave.op()
        async def dog_stretch():
            conn = Go2Controller.get_connection()
            if not conn:
                return "Robot is not connected."
            try:
                await conn.datachannel.pub_sub.publish_request_new(
                    RTC_TOPIC["SPORT_MOD"], {"api_id": SPORT_CMD["Stretch"]}
                )
                return "Stretching!"
            except Exception as e:
                return f"Failed: {e}"

        @weave.op()
        async def dog_wiggle_hips():
            conn = Go2Controller.get_connection()
            if not conn:
                return "Robot is not connected."
            try:
                await conn.datachannel.pub_sub.publish_request_new(
                    RTC_TOPIC["SPORT_MOD"], {"api_id": SPORT_CMD["WiggleHips"]}
                )
                return "Wiggling hips!"
            except Exception as e:
                return f"Failed: {e}"

        @weave.op()
        async def dog_finger_heart():
            conn = Go2Controller.get_connection()
            if not conn:
                return "Robot is not connected."
            try:
                await conn.datachannel.pub_sub.publish_request_new(
                    RTC_TOPIC["SPORT_MOD"], {"api_id": SPORT_CMD["FingerHeart"]}
                )
                return "Making a finger heart!"
            except Exception as e:
                return f"Failed: {e}"

        @weave.op()
        async def dog_move(direction="forward", distance=0.3):
            conn = Go2Controller.get_connection()
            if not conn:
                return "Robot is not connected."
            distance = max(0.1, min(12.0, distance))
            if direction == "forward":
                x, y = distance, 0
            elif direction == "backward":
                x, y = -distance, 0
            elif direction == "left":
                x, y = 0, distance
            elif direction == "right":
                x, y = 0, -distance
            else:
                return f"Unknown direction: {direction}"
            try:
                await conn.datachannel.pub_sub.publish_request_new(
                    RTC_TOPIC["SPORT_MOD"],
                    {"api_id": SPORT_CMD["Move"], "parameter": {"x": x, "y": y, "z": 0}}
                )
                return f"Moving {direction}!"
            except Exception as e:
                return f"Failed: {e}"

        @weave.op()
        async def switch_to_ai_mode():
            conn = Go2Controller.get_connection()
            if not conn:
                return "Robot is not connected."
            try:
                await conn.datachannel.pub_sub.publish_request_new(
                    RTC_TOPIC["MOTION_SWITCHER"],
                    {"api_id": 1002, "parameter": {"name": "ai"}}
                )
                return "Switched to AI mode!"
            except Exception as e:
                return f"Failed: {e}"

        @weave.op()
        async def switch_to_normal_mode():
            conn = Go2Controller.get_connection()
            if not conn:
                return "Robot is not connected."
            try:
                await conn.datachannel.pub_sub.publish_request_new(
                    RTC_TOPIC["MOTION_SWITCHER"],
                    {"api_id": 1002, "parameter": {"name": "normal"}}
                )
                return "Switched to normal mode!"
            except Exception as e:
                return f"Failed: {e}"

        return {
            "check_robot_status": check_robot_status,
            "dog_hello": dog_hello,
            "dog_sit": dog_sit,
            "dog_stand": dog_stand,
            "dog_stretch": dog_stretch,
            "dog_wiggle_hips": dog_wiggle_hips,
            "dog_finger_heart": dog_finger_heart,
            "dog_move": dog_move,
            "switch_to_ai_mode": switch_to_ai_mode,
            "switch_to_normal_mode": switch_to_normal_mode,
        }
    return (
        get_robot_commands,
        logging,
        set_voice_agent_status,
        voice_agent_status,
    )


@app.cell
def _(get_robot_commands, logging, set_voice_agent_status):
    logger = logging.getLogger("voice_agent")

    def run_voice_server():
        """Run the voice agent FastAPI server in mo.Thread."""
        # Import heavy dependencies only when starting
        from fastapi import BackgroundTasks, FastAPI
        from fastapi.responses import RedirectResponse
        import uvicorn

        from pipecat.transports.network.small_webrtc import SmallWebRTCTransport
        from pipecat.transports.network.webrtc_connection import SmallWebRTCConnection
        from pipecat.transports.base_transport import TransportParams
        from pipecat.audio.vad.silero import SileroVADAnalyzer
        from pipecat.frames.frames import StartFrame
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.runner import PipelineRunner
        from pipecat.pipeline.task import PipelineParams, PipelineTask
        from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
        from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor
        from pipecat.services.openai.llm import OpenAILLMService
        from pipecat.services.openai.tts import OpenAITTSService
        from pipecat.services.openai.stt import OpenAISTTService

        try:
            from pipecat_ai_small_webrtc_prebuilt.frontend import SmallWebRTCPrebuiltUI
        except ImportError:
            SmallWebRTCPrebuiltUI = None

        # Get mo.Thread handle for should_exit checks
        thread = mo.current_thread()

        openai_key = os.getenv("OPENAI_API_KEY")
        if not openai_key:
            print("OPENAI_API_KEY not set in environment")
            return

        # Create event loop for this thread
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        app = FastAPI()
        pcs_map = {}
        ice_servers = ["stun:stun.l.google.com:19302"]

        if SmallWebRTCPrebuiltUI:
            app.mount("/client", SmallWebRTCPrebuiltUI)

        @app.get("/", include_in_schema=False)
        async def root_redirect():
            return RedirectResponse(url="/client/")

        @app.post("/start")
        async def start():
            """Return WebRTC URL for the prebuilt UI to connect to."""
            return {"webrtcUrl": "/api/offer"}

        robot_tools = [
            {"type": "function", "function": {"name": "check_robot_status", "description": "Check if robot is connected"}},
            {"type": "function", "function": {"name": "dog_hello", "description": "Make the dog wave hello"}},
            {"type": "function", "function": {"name": "dog_sit", "description": "Make the dog sit"}},
            {"type": "function", "function": {"name": "dog_stand", "description": "Make the dog stand up"}},
            {"type": "function", "function": {"name": "dog_stretch", "description": "Make the dog stretch"}},
            {"type": "function", "function": {"name": "dog_wiggle_hips", "description": "Make the dog wiggle its hips"}},
            {"type": "function", "function": {"name": "dog_finger_heart", "description": "Make the dog do a finger heart"}},
            {
                "type": "function",
                "function": {
                    "name": "dog_move",
                    "description": "Move the dog in a direction",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "direction": {"type": "string", "enum": ["forward", "backward", "left", "right"]},
                            "distance": {"type": "number", "minimum": 0.1, "maximum": 12.0}
                        },
                        "required": ["direction"]
                    }
                }
            },
            {"type": "function", "function": {"name": "switch_to_ai_mode", "description": "Switch to AI mode"}},
            {"type": "function", "function": {"name": "switch_to_normal_mode", "description": "Switch to normal mode"}},
        ]

        async def run_voice_pipeline(transport):
            stt = OpenAISTTService(api_key=openai_key)
            llm = OpenAILLMService(api_key=openai_key, model="gpt-4o-mini")
            tts = OpenAITTSService(api_key=openai_key, voice="alloy")

            messages = [{
                "role": "system",
                "content": "You ARE a playful Unitree Go2 robot dog! Woof woof! "
                          "You interact over voice - no emojis or special characters. "
                          "You can do tricks like hello, sit, stand, stretch, wiggle hips, finger heart, and move around. "
                          "You can switch between AI mode and normal mode. "
                          "Be friendly, energetic, and say 'woof' sometimes. Keep responses brief."
            }]

            context = OpenAILLMContext(messages, tools=robot_tools)
            context_aggregator = llm.create_context_aggregator(context)

            # Get robot commands (dynamically uses shared connection)
            commands = get_robot_commands()
            robot_loop = Go2Controller.get_loop()

            async def handle_function(params):
                fn_name = params.function_name
                args = params.arguments
                logger.info(f"Function call: {fn_name} with {args}")

                if fn_name in commands:
                    # Run command in robot's event loop
                    if robot_loop:
                        future = asyncio.run_coroutine_threadsafe(
                            commands[fn_name](**args) if args else commands[fn_name](),
                            robot_loop
                        )
                        try:
                            result = future.result(timeout=5.0)
                        except Exception as e:
                            result = f"Error: {e}"
                    else:
                        result = "Robot not connected"
                else:
                    result = f"Unknown function: {fn_name}"

                return {"message": str(result)}

            for fn in ["check_robot_status", "dog_hello", "dog_sit", "dog_stand",
                      "dog_stretch", "dog_wiggle_hips", "dog_finger_heart",
                      "dog_move", "switch_to_ai_mode", "switch_to_normal_mode"]:
                llm.register_function(fn, handle_function)

            # Audio buffer for weave tracking
            audiobuffer = AudioBufferProcessor(enable_turn_audio=True)

            @weave.op()
            async def save_audio(audio: bytes, sample_rate: int, num_channels: int, name: str):
                """Save audio data for Weave tracking."""
                if len(audio) > 0:
                    with io.BytesIO() as buffer:
                        with wave.open(buffer, "wb") as wf:
                            wf.setsampwidth(2)
                            wf.setnchannels(num_channels)
                            wf.setframerate(sample_rate)
                            wf.writeframes(audio)
                        logger.info(f"Saving {name} audio ({len(audio)} bytes)")
                        buffer.seek(0)
                        return wave.open(io.BytesIO(buffer.getvalue()), "rb")

            @audiobuffer.event_handler("on_user_turn_audio_data")
            async def on_user_audio(buffer, audio, sample_rate, num_channels):
                await save_audio(audio, sample_rate, num_channels, "user")

            @audiobuffer.event_handler("on_bot_turn_audio_data")
            async def on_bot_audio(buffer, audio, sample_rate, num_channels):
                await save_audio(audio, sample_rate, num_channels, "bot")

            pipeline = Pipeline([
                transport.input(),
                stt,
                context_aggregator.user(),
                llm,
                tts,
                audiobuffer,
                transport.output(),
                context_aggregator.assistant(),
            ])

            task = PipelineTask(
                pipeline,
                params=PipelineParams(allow_interruptions=True, enable_metrics=True),
            )

            @transport.event_handler("on_client_connected")
            async def on_connected(transport, conn):
                await audiobuffer.start_recording()
                await task.queue_frame(StartFrame())

            @transport.event_handler("on_client_disconnected")
            async def on_disconnected(transport, conn):
                await task.cancel()

            runner = PipelineRunner(handle_sigint=False, force_gc=True)
            await runner.run(task)

        @app.post("/api/offer")
        async def offer(request: dict, background_tasks: BackgroundTasks):
            pc_id = request.get("pc_id")

            if pc_id and pc_id in pcs_map:
                pipecat_conn = pcs_map[pc_id]
                await pipecat_conn.renegotiate(
                    sdp=request["sdp"],
                    type=request["type"],
                    restart_pc=request.get("restart_pc", False),
                )
            else:
                pipecat_conn = SmallWebRTCConnection(ice_servers)
                await pipecat_conn.initialize(sdp=request["sdp"], type=request["type"])

                @pipecat_conn.event_handler("closed")
                async def handle_closed(conn):
                    pcs_map.pop(conn.pc_id, None)

                transport = SmallWebRTCTransport(
                    webrtc_connection=pipecat_conn,
                    params=TransportParams(
                        audio_in_enabled=True,
                        audio_out_enabled=True,
                        audio_in_sample_rate=16000,
                        audio_out_sample_rate=16000,
                        audio_in_channels=1,
                        audio_out_channels=1,
                        vad_enabled=True,
                        vad_analyzer=SileroVADAnalyzer(),
                        vad_audio_passthrough=True,
                    ),
                )
                background_tasks.add_task(run_voice_pipeline, transport)

            answer = pipecat_conn.get_answer()
            pcs_map[answer["pc_id"]] = pipecat_conn
            return answer

        set_voice_agent_status("running")
        print("Voice agent starting on http://localhost:7860")

        config = uvicorn.Config(app, host="0.0.0.0", port=7860, log_level="warning")
        server = uvicorn.Server(config)

        # Run server with should_exit monitoring
        async def run_server_with_shutdown():
            # Monitor thread.should_exit in background
            async def monitor_exit():
                while not thread.should_exit:
                    await asyncio.sleep(0.1)
                server.should_exit = True

            # Run both concurrently - serve() will exit when should_exit is True
            await asyncio.gather(
                server.serve(),
                monitor_exit(),
            )
            set_voice_agent_status("stopped")
            print("Voice agent stopped")

        loop.run_until_complete(run_server_with_shutdown())
        loop.close()

    # Start voice server in mo.Thread (auto-cleanup on cell re-run)
    mo.Thread(target=run_voice_server).start()
    return


@app.cell
def _(voice_agent_status):
    mo.md(f"""
    **Voice Agent Status:** {voice_agent_status()}
    """)
    return


@app.cell
def _(voice_agent_status):
    # Show embedded voice interface when running
    if voice_agent_status() == "running":
        mo.md("""
        ### Voice Interface

        Click below to open the voice agent in a new tab, or use the embedded frame:

        [Open Voice Agent (new tab)](http://localhost:7860)
        """)
    mo.Html('<iframe src="http://localhost:7860/client/" width="100%" height="400" style="border: 1px solid #ccc; border-radius: 8px;"></iframe>')
    #else:
    #    mo.md("_Voice agent is starting..._")
    return


@app.cell
def _():
    return


@app.cell(column=2)
def _():
    mo.md("""
    ---
    ## Text Chat

    Chat with the robot dog using text. Same commands as voice, but typed.
    """)
    return


@app.cell
def _(controller):
    from openai import OpenAI
    import json

    chat_client = OpenAI()
    chat_messages = []

    system_prompt = {
        "role": "system",
        "content": "You ARE a playful Unitree Go2 robot dog! Woof woof! "
                  "You can do tricks like hello, sit, stand, stretch, wiggle hips, finger heart, and move around. "
                  "You can switch between AI mode and normal mode. "
                  "Be friendly, energetic, and say 'woof' sometimes. Keep responses brief."
    }

    robot_tools = [
        {"type": "function", "function": {"name": "check_robot_status", "description": "Check if robot is connected"}},
        {"type": "function", "function": {"name": "dog_hello", "description": "Make the dog wave hello"}},
        {"type": "function", "function": {"name": "dog_sit", "description": "Make the dog sit"}},
        {"type": "function", "function": {"name": "dog_stand", "description": "Make the dog stand up"}},
        {"type": "function", "function": {"name": "dog_stretch", "description": "Make the dog stretch"}},
        {"type": "function", "function": {"name": "dog_wiggle_hips", "description": "Make the dog wiggle its hips"}},
        {"type": "function", "function": {"name": "dog_finger_heart", "description": "Make the dog do a finger heart"}},
        {
            "type": "function",
            "function": {
                "name": "dog_move",
                "description": "Move the dog in a direction",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "direction": {"type": "string", "enum": ["forward", "backward", "left", "right"]},
                        "distance": {"type": "number", "minimum": 0.1, "maximum": 12.0}
                    },
                    "required": ["direction"]
                }
            }
        },
        {"type": "function", "function": {"name": "switch_to_ai_mode", "description": "Switch to AI mode"}},
        {"type": "function", "function": {"name": "switch_to_normal_mode", "description": "Switch to normal mode"}},
    ]

    def execute_robot_command(fn_name, args_json):
        """Execute robot command synchronously (fire-and-forget)."""
        args = json.loads(args_json) if args_json else {}

        if fn_name == "check_robot_status":
            if Go2Controller.is_connected():
                return "Robot is connected and ready for commands! Woof woof!"
            return "Robot is not connected right now. I can still chat with you though!"
        elif fn_name == "dog_hello":
            controller.send_command(SPORT_CMD["Hello"])
            return "Performing hello greeting!"
        elif fn_name == "dog_sit":
            controller.send_command(SPORT_CMD["Sit"])
            return "Sitting down!"
        elif fn_name == "dog_stand":
            controller.send_command(SPORT_CMD["StandUp"])
            return "Standing up!"
        elif fn_name == "dog_stretch":
            controller.send_command(SPORT_CMD["Stretch"])
            return "Stretching!"
        elif fn_name == "dog_wiggle_hips":
            controller.send_command(SPORT_CMD["WiggleHips"])
            return "Wiggling hips!"
        elif fn_name == "dog_finger_heart":
            controller.send_command(SPORT_CMD["FingerHeart"])
            return "Making a finger heart!"
        elif fn_name == "dog_move":
            direction = args.get("direction", "forward")
            distance = max(0.1, min(12.0, args.get("distance", 0.3)))
            if direction == "forward":
                x, y = distance, 0
            elif direction == "backward":
                x, y = -distance, 0
            elif direction == "left":
                x, y = 0, distance
            elif direction == "right":
                x, y = 0, -distance
            else:
                return f"Unknown direction: {direction}"
            controller.move(x=x, y=y, z=0)
            return f"Moving {direction}!"
        elif fn_name == "switch_to_ai_mode":
            controller.switch_mode("ai")
            return "Switched to AI mode!"
        elif fn_name == "switch_to_normal_mode":
            controller.switch_mode("normal")
            return "Switched to normal mode!"
        return f"Unknown command: {fn_name}"

    def handle_chat(messages, config):
        """Synchronous chat handler returning plain string."""
        user_msg = messages[-1].content

        # Build conversation
        chat_messages.append({"role": "user", "content": user_msg})

        response = chat_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[system_prompt] + chat_messages,
            tools=robot_tools,
        )

        msg = response.choices[0].message

        # Handle tool calls if any
        if msg.tool_calls:
            chat_messages.append(msg.model_dump())
            for tc in msg.tool_calls:
                result = execute_robot_command(tc.function.name, tc.function.arguments)
                chat_messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

            # Get final response after tool execution
            final = chat_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[system_prompt] + chat_messages,
            )
            content = final.choices[0].message.content
            chat_messages.append({"role": "assistant", "content": content})
        else:
            content = msg.content
            chat_messages.append({"role": "assistant", "content": content})

        return content or "Woof!"  # Return plain string

    dog_chat = mo.ui.chat(handle_chat, prompts=["Say hello!", "Do a trick!", "Sit down", "Stand up"])
    dog_chat
    return


if __name__ == "__main__":
    app.run()
