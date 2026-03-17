"""
Smart Stethoscope — LED Controller Module
===========================================
Controls GPIO LEDs for visual classification feedback.
Supports simulation mode for PC testing.
"""

import logging
import time

logger = logging.getLogger(__name__)


class LEDController:
    """
    GPIO LED controller for the Smart Stethoscope.

    LEDs:
    - Green (GPIO17): Normal lung sounds
    - Yellow (GPIO27): Suspicious / needs attention
    - Red (GPIO22): Critical / urgent alert

    In simulation mode, all LED actions are printed to console.
    """

    def __init__(self, config):
        gpio_cfg = config['gpio']
        self.pin_green = gpio_cfg['led_green']
        self.pin_yellow = gpio_cfg['led_yellow']
        self.pin_red = gpio_cfg['led_red']
        self.simulation = config.get('simulation', {}).get('enabled', False)

        self.gpio = None
        self._setup_gpio()

        logger.info(f"LEDController initialized: "
                    f"G={self.pin_green}, Y={self.pin_yellow}, R={self.pin_red} "
                    f"({'SIMULATION' if self.simulation else 'HARDWARE'})")

    def _setup_gpio(self):
        """Initialize GPIO pins."""
        if self.simulation:
            logger.info("LEDs in simulation mode -- no GPIO hardware")
            return

        try:
            import RPi.GPIO as GPIO
            self.gpio = GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setwarnings(False)
            GPIO.setup(self.pin_green, GPIO.OUT, initial=GPIO.LOW)
            GPIO.setup(self.pin_yellow, GPIO.OUT, initial=GPIO.LOW)
            GPIO.setup(self.pin_red, GPIO.OUT, initial=GPIO.LOW)
            logger.info("GPIO LEDs configured")
        except (ImportError, RuntimeError) as e:
            logger.warning(f"GPIO not available ({e}), switching to simulation")
            self.simulation = True
            self.gpio = None

    def all_off(self):
        """Turn off all LEDs."""
        if self.simulation:
            logger.info("LEDs: [OFF][OFF][OFF] (all off)")
            return

        self.gpio.output(self.pin_green, self.gpio.LOW)
        self.gpio.output(self.pin_yellow, self.gpio.LOW)
        self.gpio.output(self.pin_red, self.gpio.LOW)

    def show_ready(self):
        """Brief green flash to indicate system is ready."""
        if self.simulation:
            logger.info("LEDs: [GREEN] READY")
            return

        self.all_off()
        self.gpio.output(self.pin_green, self.gpio.HIGH)
        time.sleep(0.5)
        self.gpio.output(self.pin_green, self.gpio.LOW)

    def show_recording(self):
        """Yellow LED on during recording."""
        if self.simulation:
            logger.info("LEDs: [YELLOW] RECORDING")
            return

        self.all_off()
        self.gpio.output(self.pin_yellow, self.gpio.HIGH)

    def show_processing(self):
        """Rapid yellow blink during processing."""
        if self.simulation:
            logger.info("LEDs: [YELLOW] PROCESSING")
            return

        self.all_off()
        for _ in range(3):
            self.gpio.output(self.pin_yellow, self.gpio.HIGH)
            time.sleep(0.15)
            self.gpio.output(self.pin_yellow, self.gpio.LOW)
            time.sleep(0.15)

    def show_result(self, class_name, confidence):
        """
        Display classification result via LEDs.

        - Normal → Green
        - Crackle / Wheeze → Yellow
        - Both → Red (urgent)
        - Low confidence → Yellow flash
        """
        self.all_off()

        if class_name == "Normal":
            if self.simulation:
                logger.info(f"LEDs: [GREEN] NORMAL ({confidence:.0%})")
            else:
                self.gpio.output(self.pin_green, self.gpio.HIGH)

        elif class_name == "Abnormal":
            if self.simulation:
                logger.info(f"LEDs: [RED] ABNORMAL ({confidence:.0%})")
            else:
                self.gpio.output(self.pin_red, self.gpio.HIGH)

        else:
            if self.simulation:
                logger.info(f"LEDs: [YELLOW] UNKNOWN ({confidence:.0%})")
            else:
                self.gpio.output(self.pin_yellow, self.gpio.HIGH)

    def show_error(self):
        """Rapid red blink for errors."""
        if self.simulation:
            logger.info("LEDs: [RED] ERROR")
            return

        self.all_off()
        for _ in range(5):
            self.gpio.output(self.pin_red, self.gpio.HIGH)
            time.sleep(0.1)
            self.gpio.output(self.pin_red, self.gpio.LOW)
            time.sleep(0.1)

    def show_poor_signal(self):
        """Yellow flash for poor signal quality."""
        if self.simulation:
            logger.info("LEDs: [YELLOW] POOR SIGNAL -- reposition device")
            return

        self.all_off()
        for _ in range(3):
            self.gpio.output(self.pin_yellow, self.gpio.HIGH)
            time.sleep(0.3)
            self.gpio.output(self.pin_yellow, self.gpio.LOW)
            time.sleep(0.3)

    def show_low_confidence(self):
        """Alternating yellow-green for inconclusive results."""
        if self.simulation:
            logger.info("LEDs: [YELLOW] LOW CONFIDENCE -- repeat recording")
            return

        self.all_off()
        for _ in range(3):
            self.gpio.output(self.pin_yellow, self.gpio.HIGH)
            time.sleep(0.2)
            self.gpio.output(self.pin_yellow, self.gpio.LOW)
            self.gpio.output(self.pin_green, self.gpio.HIGH)
            time.sleep(0.2)
            self.gpio.output(self.pin_green, self.gpio.LOW)

    def cleanup(self):
        """Release GPIO resources."""
        self.all_off()
        if self.gpio and not self.simulation:
            try:
                self.gpio.cleanup([self.pin_green, self.pin_yellow, self.pin_red])
            except Exception:
                pass
        logger.info("LED controller cleaned up")

    def __del__(self):
        self.cleanup()
