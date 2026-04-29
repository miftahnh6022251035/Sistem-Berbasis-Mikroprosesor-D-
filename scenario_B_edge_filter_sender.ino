/*
  Skenario B - Edge/Client-Side Filtering

  ESP32 membaca data IMU MPU6050, menjalankan particle filter 1000 partikel
  di sisi ESP32, lalu mengirim FILTERED DATA via UDP.

  Library Arduino yang dibutuhkan:
  - Adafruit MPU6050
  - Adafruit Unified Sensor

  Format UDP:
  B,seq,esp_time_us,edge_ax,edge_ay,edge_az,edge_gx,edge_gy,edge_gz,edge_processing_us

  Catatan:
  - Particle filter dibuat 1D independen untuk tiap kanal:
    ax, ay, az, gx, gy, gz.
  - Jumlah partikel setiap kanal = 1000.
*/

#include <WiFi.h>
#include <WiFiUdp.h>
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <math.h>

const char* WIFI_SSID = "DESKTOP-CRGBONO 2049 ";
const char* WIFI_PASS = "11111111";

// Ganti dengan IP Raspberry Pi VM.
// Contoh: IPAddress receiverIP(192, 168, 1, 25);
IPAddress receiverIP(192, 168, 1, 25);
const uint16_t receiverPort = 4210;

WiFiUDP udp;
Adafruit_MPU6050 mpu;

uint32_t seq = 0;
const uint32_t sampleIntervalMs = 50; // 20 Hz
uint32_t lastSampleMs = 0;

const int N_PARTICLES = 1000;
const float PROCESS_NOISE = 0.03f;
const float MEASUREMENT_NOISE = 0.15f;

float randUniform01() {
  return (random(1, 2147483646) / 2147483647.0f);
}

float randGaussian(float mean, float stddev) {
  // Box-Muller transform.
  float u1 = randUniform01();
  float u2 = randUniform01();
  float z0 = sqrtf(-2.0f * logf(u1)) * cosf(2.0f * PI * u2);
  return mean + z0 * stddev;
}

class ParticleFilter1D {
public:
  float particles[N_PARTICLES];
  float weights[N_PARTICLES];
  bool initialized;

  ParticleFilter1D() {
    initialized = false;
  }

  void initialize(float z) {
    for (int i = 0; i < N_PARTICLES; i++) {
      particles[i] = randGaussian(z, MEASUREMENT_NOISE);
      weights[i] = 1.0f / N_PARTICLES;
    }
    initialized = true;
  }

  float effectiveSampleSize() {
    float sumSq = 0.0f;
    for (int i = 0; i < N_PARTICLES; i++) {
      sumSq += weights[i] * weights[i];
    }
    if (sumSq <= 0.0f) return 0.0f;
    return 1.0f / sumSq;
  }

  void resample() {
    static float newParticles[N_PARTICLES];

    float step = 1.0f / N_PARTICLES;
    float u = randUniform01() * step;
    float c = weights[0];
    int i = 0;

    for (int j = 0; j < N_PARTICLES; j++) {
      float uj = u + j * step;
      while (uj > c && i < N_PARTICLES - 1) {
        i++;
        c += weights[i];
      }
      newParticles[j] = particles[i];
    }

    for (int j = 0; j < N_PARTICLES; j++) {
      particles[j] = newParticles[j];
      weights[j] = 1.0f / N_PARTICLES;
    }
  }

  float update(float z) {
    if (!initialized) {
      initialize(z);
    }

    float wSum = 0.0f;

    for (int i = 0; i < N_PARTICLES; i++) {
      // Prediction: x_k = x_{k-1} + process_noise.
      particles[i] += randGaussian(0.0f, PROCESS_NOISE);

      // Likelihood Gaussian.
      float diff = z - particles[i];
      float likelihood = expf(-0.5f * (diff * diff) / (MEASUREMENT_NOISE * MEASUREMENT_NOISE));
      likelihood += 1e-20f;

      weights[i] *= likelihood;
      wSum += weights[i];
    }

    if (wSum <= 0.0f) {
      for (int i = 0; i < N_PARTICLES; i++) {
        weights[i] = 1.0f / N_PARTICLES;
      }
    } else {
      for (int i = 0; i < N_PARTICLES; i++) {
        weights[i] /= wSum;
      }
    }

    if (effectiveSampleSize() < (N_PARTICLES / 2.0f)) {
      resample();
    }

    float estimate = 0.0f;
    for (int i = 0; i < N_PARTICLES; i++) {
      estimate += particles[i] * weights[i];
    }

    return estimate;
  }
};

ParticleFilter1D pf_ax;
ParticleFilter1D pf_ay;
ParticleFilter1D pf_az;
ParticleFilter1D pf_gx;
ParticleFilter1D pf_gy;
ParticleFilter1D pf_gz;

void connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);

  Serial.print("Connecting WiFi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println();
  Serial.print("ESP32 IP: ");
  Serial.println(WiFi.localIP());
}

void setupMPU6050() {
  Wire.begin(21, 22); // SDA=21, SCL=22 untuk ESP32

  if (!mpu.begin()) {
    Serial.println("MPU6050 tidak terdeteksi. Cek wiring SDA/SCL/VCC/GND.");
    while (1) {
      delay(1000);
    }
  }

  mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
  mpu.setGyroRange(MPU6050_RANGE_500_DEG);
  mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);

  Serial.println("MPU6050 OK.");
}

void setup() {
  Serial.begin(115200);
  delay(1000);

  randomSeed((uint32_t)esp_random());

  connectWiFi();
  setupMPU6050();

  udp.begin(4212); // local UDP port bebas
  Serial.println("Scenario B started: filtering on ESP32 and sending FILTERED IMU data.");
}

void loop() {
  if (millis() - lastSampleMs < sampleIntervalMs) {
    return;
  }
  lastSampleMs = millis();

  sensors_event_t accel, gyro, temp;
  mpu.getEvent(&accel, &gyro, &temp);

  float ax = accel.acceleration.x;
  float ay = accel.acceleration.y;
  float az = accel.acceleration.z;
  float gx = gyro.gyro.x;
  float gy = gyro.gyro.y;
  float gz = gyro.gyro.z;

  uint32_t t0 = micros();

  float fax = pf_ax.update(ax);
  float fay = pf_ay.update(ay);
  float faz = pf_az.update(az);
  float fgx = pf_gx.update(gx);
  float fgy = pf_gy.update(gy);
  float fgz = pf_gz.update(gz);

  uint32_t t1 = micros();
  uint32_t edgeProcessingUs = t1 - t0;

  char packet[200];
  snprintf(
    packet, sizeof(packet),
    "B,%lu,%lu,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%lu",
    (unsigned long)seq,
    (unsigned long)micros(),
    fax, fay, faz, fgx, fgy, fgz,
    (unsigned long)edgeProcessingUs
  );

  udp.beginPacket(receiverIP, receiverPort);
  udp.print(packet);
  udp.endPacket();

  Serial.println(packet);
  seq++;
}
