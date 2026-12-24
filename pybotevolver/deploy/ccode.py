"""Writes a controller as C code, and the program that runs it on the e-puck2 itself."""
from __future__ import annotations

from typing import Dict, List

from . import epuck2_driver as epuck

SQUASH = {
    "sigmoid": "1.0f / (1.0f + expf(-(x < -80.0f ? -80.0f : x > 80.0f ? 80.0f : x)))",
    "tanh": "tanhf(x)", "linear": "x", "relu": "x > 0.0f ? x : 0.0f", "elu": "x > 0.0f ? x : expf(x) - 1.0f",
}


def _number(v: float) -> str:
    s = f"{float(v):.9g}"
    return (s if any(c in s for c in ".en") else s + ".0") + "f"


def _vector(name: str, v: List[float]) -> str:
    return f"static const float {name}[{len(v)}] = {{{', '.join(map(_number, v))}}};"


def _matrix(name: str, m: List[List[float]]) -> str:
    rows = ",\n".join("    {" + ", ".join(map(_number, r)) + "}" for r in m)
    return f"static const float {name}[{len(m)}][{len(m[0])}] = {{\n{rows}\n}};"


def _dot(target: str, matrix: str, n: int, vector: str, m: int, start: str) -> List[str]:
    return [f"    for (int i = 0; i < {n}; i++) {{", f"        float sum = {start};",
            f"        for (int j = 0; j < {m}; j++) sum += {matrix}[i][j] * {vector}[j];",
            f"        {target}[i] = sum;", "    }"]


def network(spec: Dict, n_inputs: int, n_outputs: int, title: str) -> Dict[str, str]:
    """``controller.h`` and ``controller.c``: plain C99 that any robot with a C compiler can use."""
    note = "\n".join(f" * {line}" for line in title.splitlines())
    header = f"""/*
{note}
 */
#ifndef CONTROLLER_H
#define CONTROLLER_H

#define CONTROLLER_INPUTS {n_inputs}
#define CONTROLLER_OUTPUTS {n_outputs}

/* Forget everything, as at the start of a trial. */
void controller_reset(void);

/* One control step: inputs as in the simulator, outputs between 0 and 1. */
void controller_step(const float input[CONTROLLER_INPUTS], float output[CONTROLLER_OUTPUTS]);

#endif
"""
    data, code, state, reset, used = [], [], [], [], []
    if spec["kind"] == "ctrnn":
        a, b, c = n_inputs, len(spec["b_h"]), n_outputs
        used = ["sigmoid"]
        data = [_matrix("w_ih", spec["w_ih"]), _matrix("w_hh", spec["w_hh"]), _vector("b_h", spec["b_h"]),
                _vector("rate", spec["rate"]), _matrix("w_ho", spec["w_ho"]), _vector("b_o", spec["b_o"])]
        state = [f"static float h[{b}];", f"static float out[{c}];"]
        reset = [f"    for (int i = 0; i < {b}; i++) h[i] = 0.0f;", f"    for (int i = 0; i < {c}; i++) out[i] = 0.0f;"]
        squash = f"    for (int i = 0; i < {b}; i++) z[i] = act_sigmoid(h[i] + b_h[i]);"
        code = [f"    float z[{b}], change[{b}];", squash, f"    for (int i = 0; i < {b}; i++) {{",
                "        float sum = -h[i];",
                f"        for (int j = 0; j < {a}; j++) sum += w_ih[i][j] * input[j];",
                f"        for (int j = 0; j < {b}; j++) sum += w_hh[i][j] * z[j];",
                "        change[i] = sum * rate[i];", "    }",
                f"    for (int i = 0; i < {b}; i++) h[i] += change[i];", squash]
        code += [f"    for (int i = 0; i < {c}; i++) {{",
                 f"        float sum = b_o[i]{' + out[i]' if spec['accumulate'] else ''};",
                 f"        for (int j = 0; j < {b}; j++) sum += w_ho[i][j] * z[j];",
                 "        output[i] = out[i] = act_sigmoid(sum);", "    }"]
    else:
        last, m = "input", n_inputs
        if "mean" in spec:
            clip = _number(spec["clip"])
            data += [_vector("mean", spec["mean"]), _vector("scale", spec["scale"])]
            code += [f"    float x[{m}];", f"    for (int i = 0; i < {m}; i++) {{",
                     "        float v = (input[i] - mean[i]) * scale[i];",
                     f"        x[i] = v < -{clip} ? -{clip} : v > {clip} ? {clip} : v;", "    }"]
            last = "x"
        for k, layer in enumerate(spec["layers"]):
            n = len(layer["b"])
            data += [_matrix(f"w{k}", layer["w"]), _vector(f"b{k}", layer["b"])]
            used.append(layer["activation"])
            code += [f"    float y{k}[{n}];"] + _dot(f"y{k}", f"w{k}", n, last, m, f"b{k}[i]")
            code += [f"    for (int i = 0; i < {n}; i++) y{k}[i] = act_{layer['activation']}(y{k}[i]);"]
            last, m = f"y{k}", n
        if spec.get("signed"):
            code += [f"    for (int i = 0; i < {n_outputs}; i++) {{", f"        float v = ({last}[i] + 1.0f) * 0.5f;",
                     "        output[i] = v < 0.0f ? 0.0f : v > 1.0f ? 1.0f : v;", "    }"]
        else:
            code += [f"    for (int i = 0; i < {n_outputs}; i++) output[i] = {last}[i];"]
    helpers = [f"static float act_{u}(float x) {{ return {SQUASH[u]}; }}" for u in sorted(set(used))]
    source = "\n".join([f"/*\n{note}\n */", '#include "controller.h"', "", "#include <math.h>", ""] + data + [""] + state
                       + helpers + ["", "void controller_reset(void) {"] + reset + ["}", "",
                       "void controller_step(const float input[CONTROLLER_INPUTS], float output[CONTROLLER_OUTPUTS]) {"]
                       + code + ["}", ""])
    return {"controller.h": header, "controller.c": source}


MAKEFILE = """# Builds the e-puck2 program. Put https://github.com/e-puck2/e-puck2_main-processor next to this folder
# (git clone --recursive), or run: make GLOBAL_PATH=/where/it/is
PROJECT = epuck2_controller
GLOBAL_PATH ?= ../e-puck2_main-processor
CSRC += ./main.c ./controller.c
INCDIR += .
include $(GLOBAL_PATH)/Makefile
"""


def epuck2_main(robot: Dict, title: str) -> str:
    """``main.c`` for GCtronic's library, https://github.com/e-puck2/e-puck2_main-processor."""
    devices = [s["device"] for s in robot["sensors"]]
    m, x0, c = epuck.INFRARED_CURVE
    read, k = [], 0
    for s in robot["sensors"]:
        reach = _number(s["range"] * 100) if "range" in s else ""
        if s["device"] == "infrared":
            read += [f"    for (int i = 0; i < 8; i++) input[{k} + i] = infrared(get_calibrated_prox(i), {reach});"]
        elif s["device"] == "distance":
            read += ["    uint16_t mm = VL53L0X_get_dist_mm();  /* 0 until it has measured something */",
                     f"    input[{k}] = mm ? limit(1.0f - mm / 10.0f / {reach}, 0.0f, 1.0f) : 0.0f;"]
        else:
            read += [f"    light(&input[{k}]);"]
        k += s["values"]
    act, k = [], 0
    for a in robot["actuators"]:
        if a["device"] == "wheels":
            top = _number(2 * a["speed"] * epuck.STEPS_PER_METRE)
            act += [f"    left_motor_set_speed(lroundf((output[{k}] - 0.5f) * {top}));",
                    f"    right_motor_set_speed(lroundf((output[{k + 1}] - 0.5f) * {top}));"]
            k += 2
        else:
            rgb = ["0", "0", "0"]
            for ch in a["channels"]:
                rgb[ch] = f"lroundf(100.0f * output[{k}])"
                k += 1
            act += [f"    for (int i = 0; i < NUM_RGB_LED; i++) set_rgb_led(i, {', '.join(rgb)});"]
    colour = any(a["device"] == "colour" for a in robot["actuators"])
    infrared = f"""
/* Infrared reading -> closeness: 1 when touching a white wall, 0 at `reach` cm or beyond. Change the three
   numbers if your robot differs from the simulated one: raw = M (C - X0^2) / (d^2 - 2 X0 d + C), d in cm. */
#define M {_number(m)}
#define X0 {_number(x0)}
#define C {_number(c)}
static float infrared(int raw, float reach) {{
    if (raw <= 0) return 0.0f;
    float d2 = (C - X0 * X0) * (M / raw - 1.0f);
    return limit(1.0f - (X0 + (d2 > 0.0f ? sqrtf(d2) : 0.0f)) / reach, 0.0f, 1.0f);
}}
""" if "infrared" in devices else ""
    light = f"""
/* 1 for the sensor that gets the most light, 0 for the one that gets the least. Readings fall as it gets brighter. */
#define LIGHT_CONTRAST {epuck.LIGHT_CONTRAST}
static void light(float *out) {{
    int ambient[8], low = 1 << 30, high = -1;
    for (int i = 0; i < 8; i++) {{
        ambient[i] = get_ambient_light(i);
        if (ambient[i] < low) low = ambient[i];
        if (ambient[i] > high) high = ambient[i];
    }}
    for (int i = 0; i < 8; i++)
        out[i] = high - low < LIGHT_CONTRAST ? 0.0f : (float)(high - ambient[i]) / (high - low);
}}
""" if "light" in devices else ""
    tof = "distance" in devices
    dt = int(round(robot["dt"] * 1000))
    note = "\n".join(f" * {line}" for line in title.splitlines())
    limit = """
static float limit(float v, float low, float high) {
    return v < low ? low : v > high ? high : v;
}
""" if "infrared" in devices or tof else ""
    return f"""/*
{note}
 *
 * The robot waits with its body light on. Turn the selector away from 0 to start, and back to 0 to stop.
 */
#include <math.h>
#include <stdlib.h>

#include "ch.h"
#include "hal.h"
#include "memory_protection.h"
#include "main.h"
#include "leds.h"
#include "motors.h"
#include "selector.h"
#include "sensors/proximity.h"
{'#include "sensors/VL53L0X/VL53L0X.h"' + chr(10) if tof else ''}{'#include "spi_comm.h"' + chr(10) if colour else ''}
#include "controller.h"

#define STEP_MS {dt}

messagebus_t bus;
MUTEX_DECL(bus_lock);
CONDVAR_DECL(bus_condvar);
{limit}{infrared}{light}
static void control_step(void) {{
    float input[CONTROLLER_INPUTS], output[CONTROLLER_OUTPUTS];
{chr(10).join(read)}
    controller_step(input, output);
{chr(10).join(act)}
}}

int main(void) {{
    halInit();
    chSysInit();
    mpu_init();
    messagebus_init(&bus, &bus_lock, &bus_condvar);
    clear_leds();
    motors_init();
    proximity_start(FAST_UPDATE);
{'    VL53L0X_start();' + chr(10) if tof else ''}{'    spi_comm_start();' + chr(10) if colour else ''}    chThdSleepMilliseconds(500);
{'    calibrate_ir();  /* keep the space around the robot empty while it starts */' + chr(10) if 'infrared' in devices else ''}
    while (1) {{
        left_motor_set_speed(0);
        right_motor_set_speed(0);
        set_body_led(1);
        while (get_selector() == 0) chThdSleepMilliseconds(50);
        set_body_led(0);
        controller_reset();
        systime_t due = chVTGetSystemTime();
        while (get_selector() != 0) {{
            control_step();
            due += MS2ST(STEP_MS);
            chThdSleepUntil(due);
        }}
    }}
}}

#define STACK_CHK_GUARD 0xe2dee396
uintptr_t __stack_chk_guard = STACK_CHK_GUARD;

void __stack_chk_fail(void) {{
    chSysHalt("Stack smashing detected");
}}
"""
