import time
from smbus2 import SMBus

I2C_BUS = 1
WHO_AM_I = 0x75
PWR_MGMT_1 = 0x6B
ACCEL_XOUT_H = 0x3B

def to_signed_16(high, low):
    value = (high << 8) | low
    return value - 65536 if value >= 32768 else value

def main():
    print("Nextronic MPU6050 Test")
    print("Checking I2C bus", I2C_BUS, "...")

    with SMBus(I2C_BUS) as bus:
        address = None
        chip_id = None

        for candidate in (0x68, 0x69):
            try:
                identity = bus.read_byte_data(candidate, WHO_AM_I)
                print(
                    f"Device at 0x{candidate:02X}, "
                    f"WHO_AM_I = 0x{identity:02X}"
                )

                if identity in (0x68, 0x70):
                    address = candidate
                    chip_id = identity
                    break

            except OSError:
                pass

        if address is None:
            print("\nERROR: MPU6050 was not detected.")
            print("Check VCC, GND, SDA, SCL and I2C bus 1.")
            print("You can check with: sudo i2cdetect -y 1")
            return

        chip_name = "MPU6050" if chip_id == 0x68 else "MPU6500"
        print(f"\n{chip_name} detected at address 0x{address:02X}")
        bus.write_byte_data(address, PWR_MGMT_1, 0x00)
        time.sleep(0.1)

        print("Reading sensor data. Press Ctrl+C to stop.\n")

        try:
            while True:
                data = bus.read_i2c_block_data(
                    address, ACCEL_XOUT_H, 14
                )

                ax = to_signed_16(data[0], data[1])
                ay = to_signed_16(data[2], data[3])
                az = to_signed_16(data[4], data[5])

                temp_raw = to_signed_16(data[6], data[7])

                gx = to_signed_16(data[8], data[9])
                gy = to_signed_16(data[10], data[11])
                gz = to_signed_16(data[12], data[13])

                if chip_id == 0x70:
                    temp_c = temp_raw / 333.87 + 21.0
                else:
                    temp_c = temp_raw / 340.0 + 36.53

                # Default ranges: accelerometer +/-2g,
                # gyroscope +/-250 degrees/second.
                print(
                    f"Accel (g): X={ax/16384:7.3f} "
                    f"Y={ay/16384:7.3f} Z={az/16384:7.3f} | "
                    f"Gyro (deg/s): X={gx/131:7.2f} "
                    f"Y={gy/131:7.2f} Z={gz/131:7.2f} | "
                    f"Temp={temp_c:5.2f} C",
                    flush=True,
                )

                time.sleep(0.25)

        except KeyboardInterrupt:
            print("\nMPU6050 test stopped.")

if __name__ == "__main__":
    main()
