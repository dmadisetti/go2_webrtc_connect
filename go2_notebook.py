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
    import json
    import os
    import time
    import cv2
    import anywidget
    import traitlets
    import weave
    from openai import OpenAI
    from go2_webrtc_driver.webrtc_driver import (
        Go2WebRTCConnection,
        WebRTCConnectionMethod,
    )
    from go2_webrtc_driver.constants import RTC_TOPIC, SPORT_CMD
    from stt_widget import SpeechToTextWidget
    from mopad import GamepadWidget

    weave.init(
        project_name="dog-agent-notebook",
        settings={
            "print_call_link": False,
            "log_level": "ERROR",
        },
    )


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
        serial = None #os.getenv("GO2_SERIAL_NUMBER")
        ip = None # os.getenv("GO2_ROBOT_IP")

        if serial:
            print(f"Connecting via LocalSTA with serial: {serial}")
            return Go2WebRTCConnection(
                WebRTCConnectionMethod.LocalSTA, serialNumber=serial
            )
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
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            Go2Controller._shared_loop = loop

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

                    Go2Controller._shared_conn.video.add_track_callback(
                        recv_frames
                    )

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

            try:
                loop.run_until_complete(main())
            finally:
                loop.close()

        mo.Thread(target=run_video_loop).start()

    @weave.op()
    def send_command(self, api_id, parameter=None):
        """Send SPORT_CMD to the robot via the asyncio loop."""
        if (
            Go2Controller._shared_conn
            and Go2Controller._shared_loop
            and Go2Controller._connected
        ):

            async def _send():
                try:
                    payload = {"api_id": api_id}
                    if parameter is not None:
                        payload["parameter"] = parameter
                    await Go2Controller._shared_conn.datachannel.pub_sub.publish_request_new(
                        RTC_TOPIC["SPORT_MOD"], payload
                    )
                except Exception:
                    pass

            asyncio.run_coroutine_threadsafe(
                _send(), Go2Controller._shared_loop
            )

    @weave.op()
    def move(self, x=0.0, y=0.0, z=0.0):
        """Move the robot with velocity (x: forward/back, y: strafe, z: rotation)."""
        from go2_webrtc_driver.constants import SPORT_CMD

        self.send_command(SPORT_CMD["Move"], {"x": x, "y": y, "z": z})

    @weave.op()
    def switch_mode(self, mode: str):
        """Switch robot mode ('ai' or 'normal')."""
        if (
            Go2Controller._shared_conn
            and Go2Controller._shared_loop
            and Go2Controller._connected
        ):

            async def _switch():
                try:
                    await Go2Controller._shared_conn.datachannel.pub_sub.publish_request_new(
                        RTC_TOPIC["MOTION_SWITCHER"],
                        {"api_id": 1002, "parameter": {"name": mode}},
                    )
                    print(f"Switched to {mode} mode")
                except Exception as e:
                    print(f"Mode switch error: {e}")

            asyncio.run_coroutine_threadsafe(
                _switch(), Go2Controller._shared_loop
            )


@app.function
def get_system_prompt():
    """System prompt for the robot dog persona."""
    return {
        "role": "system",
        "content": "You ARE a playful Unitree Go2 robot dog! Woof woof! "
        "You can do tricks like hello, sit, stand, stretch, wiggle hips, finger heart, and move around. "
        "You can switch between AI mode and normal mode. "
        "Be friendly, energetic, and say 'woof' sometimes. Keep responses brief.",
    }


@app.function
def get_robot_tools():
    """Tool definitions for robot commands."""
    return [
        {
            "type": "function",
            "function": {
                "name": "check_robot_status",
                "description": "Check if robot is connected",
            },
        },
        {
            "type": "function",
            "function": {
                "name": "dog_hello",
                "description": "Make the dog wave hello",
            },
        },
        {
            "type": "function",
            "function": {"name": "dog_sit", "description": "Make the dog sit"},
        },
        {
            "type": "function",
            "function": {
                "name": "dog_stand",
                "description": "Make the dog stand up",
            },
        },
        {
            "type": "function",
            "function": {
                "name": "dog_stretch",
                "description": "Make the dog stretch",
            },
        },
        {
            "type": "function",
            "function": {
                "name": "dog_wiggle_hips",
                "description": "Make the dog wiggle its hips",
            },
        },
        {
            "type": "function",
            "function": {
                "name": "dog_finger_heart",
                "description": "Make the dog do a finger heart",
            },
        },
        {
            "type": "function",
            "function": {
                "name": "dog_move",
                "description": "Move the dog in a direction",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "direction": {
                            "type": "string",
                            "enum": ["forward", "backward", "left", "right"],
                        },
                        "distance": {
                            "type": "number",
                            "minimum": 0.1,
                            "maximum": 12.0,
                        },
                    },
                    "required": ["direction"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "switch_to_ai_mode",
                "description": "Switch to AI mode",
            },
        },
        {
            "type": "function",
            "function": {
                "name": "switch_to_normal_mode",
                "description": "Switch to normal mode",
            },
        },
        {
            "type": "function",
            "function": {
                "name": "wait",
                "description": "Wait/pause for a specified number of seconds before the next action",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "seconds": {
                            "type": "number",
                            "minimum": 0.1,
                            "maximum": 30.0,
                            "description": "Number of seconds to wait",
                        },
                    },
                    "required": ["seconds"],
                },
            },
        },
    ]


@app.function
@weave.op()
def execute_robot_command(controller, fn_name, args_json):
    """Execute robot command synchronously. Shared by voice and chat."""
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
    elif fn_name == "wait":
        seconds = max(0.1, min(30.0, args.get("seconds", 1.0)))
        time.sleep(seconds)
        return f"Waited {seconds} seconds!"
    return f"Unknown command: {fn_name}"


@app.cell
def _():
    # Create the video widget instance
    video_widget = mo.ui.anywidget(Go2VideoWidget())
    return (video_widget,)


@app.cell
def _(video_widget):
    # Create controller and start connection
    controller = Go2Controller(video_widget)
    controller.start()
    return (controller,)


@app.cell
def _(video_widget):
    mo.vstack(
        [
            mo.md("## Dog Agent Notebook - Go2 Robot Control"),
            video_widget,
        ]
    )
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

    mo.vstack(
        [
            mo.md("### Basic Controls"),
            mo.hstack(
                [
                    stand_up_btn,
                    stand_down_btn,
                    sit_btn,
                    damp_btn,
                    recovery_btn,
                    balance_btn,
                ],
                justify="start",
            ),
        ]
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

    mo.vstack(
        [
            mo.md("### Mode Switching"),
            mo.hstack([ai_mode_btn, normal_mode_btn], justify="start"),
        ]
    )
    return


@app.cell
def _():
    gamepad = mo.ui.anywidget(GamepadWidget())
    return (gamepad,)


@app.cell
def _(gamepad, x, y, z):
    mo.vstack(
        [
            mo.md("### Gamepad Control"),
            gamepad,
            mo.md(f"Axes: x={x:.2f}, y={y:.2f}, z={z:.2f}"),
        ]
    )
    return


@app.cell
def _(controller, gamepad):
    axes = (
        gamepad.value.get("axes", [0, 0, 0, 0]) if gamepad.value else [0, 0, 0, 0]
    )

    # Map axes to movement (with deadzone)
    deadzone = 0.1
    x = -axes[1] if abs(axes[1]) > deadzone else 0  # Left stick Y (inverted)
    y = -axes[0] if abs(axes[0]) > deadzone else 0  # Left stick X
    z = -axes[2] if abs(axes[2]) > deadzone else 0  # Right stick X

    # Scale velocities
    x *= 0.5  # Max forward speed
    y *= 0.3  # Max strafe speed
    z *= 0.5  # Max rotation speed

    # Send movement if any input
    if x != 0 or y != 0 or z != 0:
        controller.move(x=x, y=y, z=z)
    return x, y, z


@app.cell
def _(controller):
    # Manual movement controls (fallback)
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
        label="STOP",
        on_click=lambda _: controller.send_command(SPORT_CMD["StopMove"]),
    )

    mo.vstack(
        [
            mo.md("### Manual Movement"),
            mo.vstack(
                [
                    mo.hstack(
                        [mo.md(""), forward_btn, mo.md("")], justify="center"
                    ),
                    mo.hstack([left_btn, stop_btn, right_btn], justify="center"),
                    mo.hstack(
                        [rotate_left_btn, backward_btn, rotate_right_btn],
                        justify="center",
                    ),
                ]
            ),
        ]
    )
    return


@app.cell
def _(controller):
    # Trick buttons
    hello_btn = mo.ui.button(
        label="Hello",
        on_click=lambda _: controller.send_command(SPORT_CMD["Hello"]),
    )
    stretch_btn = mo.ui.button(
        label="Stretch",
        on_click=lambda _: controller.send_command(SPORT_CMD["Stretch"]),
    )
    dance1_btn = mo.ui.button(
        label="Dance 1",
        on_click=lambda _: controller.send_command(SPORT_CMD["Dance1"]),
    )
    dance2_btn = mo.ui.button(
        label="Dance 2",
        on_click=lambda _: controller.send_command(SPORT_CMD["Dance2"]),
    )
    wiggle_btn = mo.ui.button(
        label="Wiggle",
        on_click=lambda _: controller.send_command(SPORT_CMD["WiggleHips"]),
    )
    wallow_btn = mo.ui.button(
        label="Wallow",
        on_click=lambda _: controller.send_command(SPORT_CMD["Wallow"]),
    )
    finger_heart_btn = mo.ui.button(
        label="Finger Heart",
        on_click=lambda _: controller.send_command(SPORT_CMD["FingerHeart"]),
    )

    mo.vstack(
        [
            mo.md("### Tricks"),
            mo.hstack(
                [
                    hello_btn,
                    stretch_btn,
                    dance1_btn,
                    dance2_btn,
                    wiggle_btn,
                    wallow_btn,
                    finger_heart_btn,
                ],
                justify="start",
            ),
        ]
    )
    return


@app.cell
def _(video_widget):
    frame = video_widget.frame
    frame_info = (
        mo.md(f"""
    **Frame Info:**
    - Shape: `{frame.shape}`
    - Dtype: `{frame.dtype}`
    - Size: `{frame.size}` pixels
    - Memory: `{frame.nbytes / 1024:.1f}` KB
        """)
        if frame is not None
        else mo.md("_No frame captured yet_")
    )
    mo.vstack([mo.md("### Frame Data"), frame_info])
    return


@app.function
@weave.op()
def process_voice_command(transcript, controller):
    """Process voice transcript and return response text + audio URL."""
    client = OpenAI()

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[get_system_prompt(), {"role": "user", "content": transcript}],
        tools=get_robot_tools(),
    )

    msg = response.choices[0].message
    result_text = ""

    if msg.tool_calls:
        # Execute commands and collect results
        tool_results = []
        for tc in msg.tool_calls:
            result = execute_robot_command(
                controller, tc.function.name, tc.function.arguments
            )
            tool_results.append({"tool_call_id": tc.id, "content": result})

        # Get follow-up response with tool results
        final = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                get_system_prompt(),
                {"role": "user", "content": transcript},
                msg.model_dump(),
                *[
                    {
                        "role": "tool",
                        "tool_call_id": r["tool_call_id"],
                        "content": r["content"],
                    }
                    for r in tool_results
                ],
            ],
        )
        result_text = final.choices[0].message.content or "Woof!"
    else:
        result_text = msg.content or "Woof!"

    # Generate TTS audio response
    speech_response = client.audio.speech.create(
        model="tts-1",
        voice="alloy",
        input=result_text,
        response_format="mp3",
    )
    audio_url = f"data:audio/mp3;base64,{base64.b64encode(speech_response.content).decode()}"

    return result_text, audio_url


@app.cell
def _():
    return


@app.cell(column=1)
def _():
    mo.md("""
    ---
    ## Text Chat

    Chat with the robot dog using text. Same commands as voice, but typed.
    """)
    return


@app.cell
def _(controller):
    chat_client = OpenAI()

    @weave.op()
    def _handle_chat_traced(user_msg):
        """Traced chat handler."""
        chat_messages = [{"role": "user", "content": user_msg}]

        response = chat_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[get_system_prompt()] + chat_messages,
            tools=get_robot_tools(),
        )

        msg = response.choices[0].message

        if msg.tool_calls:
            chat_messages.append(msg.model_dump())
            for tc in msg.tool_calls:
                result = execute_robot_command(
                    controller, tc.function.name, tc.function.arguments
                )
                chat_messages.append(
                    {"role": "tool", "tool_call_id": tc.id, "content": str(result)}
                )

            final = chat_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[get_system_prompt()] + chat_messages,
            )
            content = final.choices[0].message.content
        else:
            content = msg.content

        return content or "Woof!"

    def handle_chat(messages, config):
        """Wrapper that ensures string return for marimo."""
        user_msg = messages[-1].content
        result = _handle_chat_traced(user_msg)
        return str(result)

    dog_chat = mo.ui.chat(
        handle_chat, prompts=["Say hello!", "Do a trick!", "Sit down", "Stand up"]
    )
    dog_chat
    return


@app.cell
def _():
    return


@app.cell(column=2)
def _():
    # Create speech-to-text widget
    voice_widget = mo.ui.anywidget(SpeechToTextWidget())
    return (voice_widget,)


@app.cell
def _(voice_widget):
    voice_widget
    return


@app.cell
def _(controller, voice_widget):
    # Reading transcript creates reactive dependency
    transcript = voice_widget.transcript

    # Skip if empty - use the string value directly
    if not transcript or not transcript.strip():
        mo.stop(
            True,
            mo.vstack(
                [
                    mo.md("### Voice Control"),
                    # voice_widget,
                    mo.md(
                        "_Speak to control the robot (uses browser WebKit Speech API)_"
                    ),
                ]
            ),
        )

    # Process the transcript using traced helper
    result_text, audio_url = process_voice_command(transcript, controller)

    mo.vstack(
        [
            mo.md("### Voice Control"),
            # voice_widget,
            mo.md(f"**You said:** {transcript}"),
            mo.md(f"**Dog says:** {result_text}"),
            mo.audio(src=audio_url),
        ]
    )
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
