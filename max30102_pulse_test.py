import time
from collections import deque
from statistics import median

from smbus2 import SMBus, i2c_msg

BUS = 1
ADDR = 0x57
SAMPLE_RATE = 100

REG_FIFO_WR_PTR = 0x04
REG_OVF_COUNTER = 0x05
REG_FIFO_RD_PTR = 0x06
REG_FIFO_DATA = 0x07
REG_FIFO_CONFIG = 0x08
REG_MODE_CONFIG = 0x09
REG_SPO2_CONFIG = 0x0A
REG_RED_LED = 0x0C
REG_IR_LED = 0x0D
REG_PART_ID = 0xFF


def read_reg(bus, reg):
    return bus.read_byte_data(ADDR, reg)


def write_reg(bus, reg, value):
    bus.write_byte_data(ADDR, reg, value)


def read_one_sample(bus):
    message = i2c_msg.read(ADDR, 6)
    bus.i2c_rdwr(
        i2c_msg.write(ADDR, [REG_FIFO_DATA]),
        message,
    )
    data = list(message)

    red = ((data[0] & 0x03) << 16) | (data[1] << 8) | data[2]
    ir = ((data[3] & 0x03) << 16) | (data[4] << 8) | data[5]
    return red, ir


def main():
    with SMBus(BUS) as bus:
        part_id = read_reg(bus, REG_PART_ID)
        print(f"MAX30102 PART_ID = 0x{part_id:02X}")

        if part_id != 0x15:
            print("Unexpected sensor ID. Stopping.")
            return

        # Reset and configure the sensor.
        write_reg(bus, REG_MODE_CONFIG, 0x40)
        time.sleep(0.1)

        write_reg(bus, REG_FIFO_WR_PTR, 0)
        write_reg(bus, REG_OVF_COUNTER, 0)
        write_reg(bus, REG_FIFO_RD_PTR, 0)

        # No hardware averaging; FIFO rollover enabled.
        write_reg(bus, REG_FIFO_CONFIG, 0x10)

        # RED + IR mode, 100 samples/sec, 411 us pulse width.
        write_reg(bus, REG_SPO2_CONFIG, 0x27)
        write_reg(bus, REG_RED_LED, 0x24)
        write_reg(bus, REG_IR_LED, 0x24)
        write_reg(bus, REG_MODE_CONFIG, 0x03)

        print("Place your finger gently over the sensor.")
        print("Keep it still for 10-15 seconds.")
        print("Experimental pulse estimate; Ctrl+C to stop.\n")

        baseline = None
        filtered = 0.0
        amplitude = 20.0
        previous_2 = 0.0
        previous_1 = 0.0
        sample_index = 0
        last_peak = None
        bpm_values = deque(maxlen=5)
        latest_ir = 0
        latest_ac = 0.0
        last_report = time.monotonic()

        try:
            while True:
                write_ptr = read_reg(bus, REG_FIFO_WR_PTR) & 0x1F
                read_ptr = read_reg(bus, REG_FIFO_RD_PTR) & 0x1F
                available = (write_ptr - read_ptr) & 0x1F

                for _ in range(available):
                    _, ir = read_one_sample(bus)
                    latest_ir = ir

                    if baseline is None:
                        baseline = float(ir)
                        sample_index += 1
                        continue

                    # Remove slow changes in light level.
                    baseline += 0.01 * (ir - baseline)
                    ac = ir - baseline

                    # Smooth the pulse waveform slightly.
                    filtered = 0.4 * ac + 0.6 * filtered
                    amplitude += 0.02 * (abs(filtered) - amplitude)
                    threshold = max(20.0, amplitude * 0.70)
                    latest_ac = filtered

                    # Find a local maximum after a short warm-up.
                    is_peak = (
                        sample_index > 200
                        and previous_2 < previous_1
                        and previous_1 >= filtered
                        and previous_1 > threshold
                    )

                    if is_peak and (
                        last_peak is None
                        or sample_index - last_peak >= 40
                    ):
                        if last_peak is not None:
                            interval = sample_index - last_peak
                            bpm = 60.0 * SAMPLE_RATE / interval

                            if 40 <= bpm <= 180:
                                bpm_values.append(bpm)

                        last_peak = sample_index

                    previous_2 = previous_1
                    previous_1 = filtered
                    sample_index += 1

                now = time.monotonic()
                if now - last_report >= 2.0:
                    if len(bpm_values) >= 2:
                        bpm_text = f"{median(bpm_values):.0f} BPM (experimental)"
                    else:
                        bpm_text = "collecting pulse signal..."

                    print(
                        f"IR={latest_ir:6d} | "
                        f"pulse_wave={latest_ac:7.1f} | "
                        f"{bpm_text}",
                        flush=True,
                    )
                    last_report = now

                time.sleep(0.005)

        except KeyboardInterrupt:
            print("\nPulse test stopped.")

        finally:
            write_reg(bus, REG_MODE_CONFIG, 0x80)
            print("Sensor placed in shutdown mode.")


if __name__ == "__main__":
    try:
        main()
    except OSError as exc:
        print(f"I2C error: {exc}")
