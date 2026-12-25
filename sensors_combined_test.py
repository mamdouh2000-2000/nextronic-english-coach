import time
from smbus2 import SMBus, i2c_msg

I2C_BUS = 1

MPU_ADDRESSES = (0x68, 0x69)
MPU_WHO_AM_I = 0x75
MPU_PWR_MGMT_1 = 0x6B
MPU_GYRO_CONFIG = 0x1B
MPU_ACCEL_CONFIG = 0x1C
MPU_ACCEL_XOUT_H = 0x3B

MAX_ADDR = 0x57
MAX_PART_ID = 0xFF
MAX_FIFO_WR_PTR = 0x04
MAX_OVF_COUNTER = 0x05
MAX_FIFO_RD_PTR = 0x06
MAX_FIFO_DATA = 0x07
MAX_FIFO_CONFIG = 0x08
MAX_MODE_CONFIG = 0x09
MAX_SPO2_CONFIG = 0x0A
MAX_RED_LED = 0x0C
MAX_IR_LED = 0x0D


def signed16(high, low):
    value = (high << 8) | low
    return value - 65536 if value >= 32768 else value


def read_register(bus, address, register):
    return bus.read_byte_data(address, register)


def write_register(bus, address, register, value):
    bus.write_byte_data(address, register, value)


def detect_mpu(bus):
    for address in MPU_ADDRESSES:
        try:
            identity = read_register(bus, address, MPU_WHO_AM_I)
            if identity in (0x68, 0x70):
                return address, identity
        except OSError:
            continue

    raise RuntimeError(
        "MPU not detected. Expected address 0x68/0x69 "
        "and WHO_AM_I 0x68 or 0x70."
    )


def read_mpu(bus, address):
    data = bus.read_i2c_block_data(
        address, MPU_ACCEL_XOUT_H, 14
    )

    ax = signed16(data[0], data[1]) / 16384.0
    ay = signed16(data[2], data[3]) / 16384.0
    az = signed16(data[4], data[5]) / 16384.0

    temp_raw = signed16(data[6], data[7])
    temperature = (
        temp_raw / 333.87 + 21.0
        if address is not None
        else temp_raw / 340.0 + 36.53
    )

    gx = signed16(data[8], data[9]) / 131.0
    gy = signed16(data[10], data[11]) / 131.0
    gz = signed16(data[12], data[13]) / 131.0

    return ax, ay, az, gx, gy, gz, temperature


def read_max_sample(bus):
    message = i2c_msg.read(MAX_ADDR, 6)
    bus.i2c_rdwr(
        i2c_msg.write(MAX_ADDR, [MAX_FIFO_DATA]),
        message,
    )
    data = list(message)

    red = (
        ((data[0] & 0x03) << 16)
        | (data[1] << 8)
        | data[2]
    )
    ir = (
        ((data[3] & 0x03) << 16)
        | (data[4] << 8)
        | data[5]
    )
    return red, ir


def configure_max30102(bus):
    part_id = read_register(bus, MAX_ADDR, MAX_PART_ID)
    if part_id != 0x15:
        raise RuntimeError(
            f"Unexpected MAX30102 PART_ID: 0x{part_id:02X}"
        )

    # Reset sensor and allow it time to restart.
    write_register(bus, MAX_ADDR, MAX_MODE_CONFIG, 0x40)
    time.sleep(0.1)

    # Clear FIFO pointers.
    write_register(bus, MAX_ADDR, MAX_FIFO_WR_PTR, 0)
    write_register(bus, MAX_ADDR, MAX_OVF_COUNTER, 0)
    write_register(bus, MAX_ADDR, MAX_FIFO_RD_PTR, 0)

    # One sample per FIFO entry; FIFO rollover enabled.
    write_register(bus, MAX_ADDR, MAX_FIFO_CONFIG, 0x10)

    # Red + IR mode, 100 samples/sec, 18-bit conversion.
    write_register(bus, MAX_ADDR, MAX_SPO2_CONFIG, 0x27)

    # Starting LED current.
    write_register(bus, MAX_ADDR, MAX_RED_LED, 0x24)
    write_register(bus, MAX_ADDR, MAX_IR_LED, 0x24)

    # Enable SpO2 mode.
    write_register(bus, MAX_ADDR, MAX_MODE_CONFIG, 0x03)

    return part_id


def main():
    print("Nextronic - Combined Sensor Test")
    print("Bus: I2C-1")
    print("Press Ctrl+C to stop.\n")

    with SMBus(I2C_BUS) as bus:
        mpu_address, mpu_id = detect_mpu(bus)
        print(
            f"Motion sensor found at 0x{mpu_address:02X}; "
            f"WHO_AM_I=0x{mpu_id:02X}"
        )

        max_id = configure_max30102(bus)
        print(
            f"MAX30102 found at 0x{MAX_ADDR:02X}; "
            f"PART_ID=0x{max_id:02X}"
        )

        # Wake the motion sensor and use +/-2g, +/-250 degrees/sec.
        write_register(bus, mpu_address, MPU_PWR_MGMT_1, 0x00)
        write_register(bus, mpu_address, MPU_GYRO_CONFIG, 0x00)
        write_register(bus, mpu_address, MPU_ACCEL_CONFIG, 0x00)

        time.sleep(0.2)

        latest_red = None
        latest_ir = None
        last_print = 0.0

        print("\nPlace your finger gently on MAX30102.")
        print("Move the motion sensor slowly to test acceleration.\n")

        try:
            while True:
                # Drain available MAX30102 samples.
                write_ptr = read_register(
                    bus, MAX_ADDR, MAX_FIFO_WR_PTR
                ) & 0x1F
                read_ptr = read_register(
                    bus, MAX_ADDR, MAX_FIFO_RD_PTR
                ) & 0x1F

                available = (write_ptr - read_ptr) & 0x1F

                for _ in range(available):
                    latest_red, latest_ir = read_max_sample(bus)

                # Read the motion sensor on the same loop.
                ax, ay, az, gx, gy, gz, temp = read_mpu(
                    bus, mpu_address
                )

                now = time.monotonic()

                # Print five times per second, not every sample.
                if now - last_print >= 0.2:
                    if latest_ir is None:
                        optical = "MAX waiting for samples"
                    else:
                        optical = (
                            f"RED={latest_red:6d} "
                            f"IR={latest_ir:6d}"
                        )

                    print(
                        f"Accel(g) X={ax:6.2f} Y={ay:6.2f} "
                        f"Z={az:6.2f} | "
                        f"Gyro(dps) X={gx:7.1f} Y={gy:7.1f} "
                        f"Z={gz:7.1f} | "
                        f"T={temp:5.1f}C | {optical}",
                        flush=True,
                    )
                    last_print = now

                time.sleep(0.01)

        except KeyboardInterrupt:
            print("\nSensor test stopped.")

        finally:
            try:
                write_register(bus, MAX_ADDR, MAX_MODE_CONFIG, 0x80)
                print("MAX30102 placed in shutdown mode.")
            except OSError:
                pass


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError) as exc:
        print(f"\nERROR: {exc}")
        print("Check the wiring and run: sudo i2cdetect -y 1")
