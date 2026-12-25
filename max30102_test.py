import time
from smbus2 import SMBus, i2c_msg

BUS = 1
ADDR = 0x57

REG_FIFO_WR_PTR = 0x04
REG_FIFO_RD_PTR = 0x06
REG_FIFO_DATA = 0x07
REG_FIFO_CONFIG = 0x08
REG_MODE_CONFIG = 0x09
REG_SPO2_CONFIG = 0x0A
REG_RED_LED = 0x0C
REG_IR_LED = 0x0D
REG_PART_ID = 0xFF


def read_register(bus, register):
    return bus.read_byte_data(ADDR, register)


def write_register(bus, register, value):
    bus.write_byte_data(ADDR, register, value)


def read_fifo_sample(bus):
    # Each sample contains 3 bytes RED and 3 bytes IR.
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
    print("Nextronic MAX30102 Test")
    print(f"Checking I2C bus {BUS}, address 0x{ADDR:02X}...")

    with SMBus(BUS) as bus:
        try:
            part_id = read_register(bus, REG_PART_ID)
        except OSError as exc:
            print("\nERROR: No response from MAX30102.")
            print("Check power and SDA/SCL wiring.")
            print("Run: sudo i2cdetect -y 1")
            print(f"Details: {exc}")
            return

        print(f"PART_ID = 0x{part_id:02X}")

        if part_id != 0x15:
            print("Unexpected PART_ID; this may not be a MAX30102.")
            return

        print("MAX30102 detected!")

        # Soft reset.
        write_register(bus, REG_MODE_CONFIG, 0x40)
        time.sleep(0.1)

        # Clear FIFO pointers.
        write_register(bus, REG_FIFO_WR_PTR, 0)
        write_register(bus, 0x05, 0)  # Overflow counter
        write_register(bus, REG_FIFO_RD_PTR, 0)

        # Average 4 samples; enable FIFO rollover.
        write_register(bus, REG_FIFO_CONFIG, 0x50)

        # SpO2 mode: RED + IR, 100 samples/second.
        write_register(bus, REG_SPO2_CONFIG, 0x27)

        # Conservative starting LED current.
        write_register(bus, REG_RED_LED, 0x24)
        write_register(bus, REG_IR_LED, 0x24)

        # Start measurements.
        write_register(bus, REG_MODE_CONFIG, 0x03)

        print("\nPlace your fingertip gently over the sensor.")
        print("Shield it from strong room light.")
        print("Reading raw RED and IR values; Ctrl+C to stop.\n")

        try:
            while True:
                write_ptr = read_register(bus, REG_FIFO_WR_PTR) & 0x1F
                read_ptr = read_register(bus, REG_FIFO_RD_PTR) & 0x1F
                available = (write_ptr - read_ptr) & 0x1F

                latest = None

                for _ in range(available):
                    latest = read_fifo_sample(bus)

                if latest is not None:
                    red, ir = latest
                    print(
                        f"RED={red:6d} | IR={ir:6d}",
                        flush=True,
                    )

                time.sleep(0.05)

        except KeyboardInterrupt:
            print("\nTest stopped.")

        finally:
            # Turn the sensor LEDs off when the test ends.
            write_register(bus, REG_MODE_CONFIG, 0x80)
            print("Sensor placed in shutdown mode.")


if __name__ == "__main__":
    try:
        main()
    except PermissionError:
        print("Permission denied: check access to /dev/i2c-1.")
    except OSError as exc:
        print(f"I2C communication error: {exc}")
