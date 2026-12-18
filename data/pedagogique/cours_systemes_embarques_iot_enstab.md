# Support de Cours — Systèmes Embarqués, Temps Réel et IoT (ENSTAB)

**Module :** Systèmes Embarqués & Objets Connectés (Département Électricité / Électronique — TIISE / EAN)  
**Crédits :** 4 ECTS — **Volume horaire :** 21h Cours / 14h TD / 14h TP  

---

## 1. Architecture des Microcontrôleurs et Systèmes Embarqués

Un système embarqué est un système informatique autonome dédié à une tâche temps réel précise sous contraintes strictes d'énergie, de mémoire et de latence :
- **Microcontrôleurs ARM Cortex-M (ex. STM32) :** architecture RISC 32 bits, mémoire Flash (programme), SRAM (données), périphériques intégrés (Timers, ADC/DAC, GPIO, DMA).
- **DMA (Direct Memory Access) :** permet aux périphériques de transférer des données directement vers/depuis la RAM sans mobiliser le processeur, réduisant la latence et la consommation énergétique.
- **Interruptions (IRQ / NVIC) :** mécanisme prioritaire interrompant la boucle principale pour traiter immédiatement un événement matériel (front d'horloge, réception UART, fin de conversion ADC).

---

## 2. Bus de Communication Embarqués (I2C, SPI, UART, CAN)

| Bus | Fils principaux | Mode / Vitesse typique | Usage privilégié |
|---|---|---|---|
| **UART** | 2 fils (`TX`, `RX`) | Asynchrone, point-à-point (jusqu'à quelques Mbps) | Console de débogage, modules GPS/GSM |
| **I2C** | 2 fils (`SDA`, `SCL`) | Synchrone multi-maîtres / multi-esclaves avec adressage 7/10 bits (100 kHz – 3.4 MHz) | Capteurs environnementaux, horloges RTC, EEPROM |
| **SPI** | 4 fils (`MOSI`, `MISO`, `SCLK`, `CS`) | Synchrone full-duplex très haut débit (10 – 50+ Mbps) | Écrans LCD, cartes SD, mémoires Flash, modules RF |
| **CAN** | 2 fils différentiels (`CAN_H`, `CAN_L`) | Multi-maîtres robuste aux perturbations électromagnétiques (jusqu'à 1 Mbps, CAN-FD 5+ Mbps) | Automobile, robotique industrielle, drones |

---

## 3. Systèmes d'Exploitation Temps Réel (RTOS — FreeRTOS)

Lorsque plusieurs tâches critiques doivent s'exécuter avec des échéances déterministes :
- **Ordonnanceur préemptif par priorités :** la tâche prête de plus haute priorité obtient immédiatement le processeur.
- **Synchronisation et communication inter-tâches :**
  - **Sémaphores & Mutex :** protègent les ressources partagées (bus SPI, port série). Un **Mutex** supporte l'héritage de priorité pour éviter l'inversion de priorité.
  - **Files de messages (Queues) :** transmettent des données de manière thread-safe entre une interruption (ISR) ou une tâche capteur et une tâche réseau.
- **Temps réel dur vs mou :** en temps réel dur (ex. contrôle moteur, airbag), tout dépassement d'échéance constitue une défaillance critique ; en temps réel mou (ex. télémétrie IoT), un retard occasionnel dégrade la qualité sans accident.

---

## 4. Protocoles IoT et Edge AI

- **MQTT (Message Queuing Telemetry Transport) :** protocole léger Publish/Subscribe sur TCP/IP via un broker (Mosquitto), idéal pour la télémétrie (QoS 0, 1 ou 2).
- **LoRaWAN :** réseau LPWAN longue portée (plusieurs kilomètres en zone dégagée) et très basse consommation pour capteurs agricoles ou Smart Grid de la Technopole.
- **Edge AI (TinyML) :** exécution de modèles de Machine Learning quantifiés (int8, TensorFlow Lite Micro) directement sur microcontrôleur pour réduire la bande passante, préserver la confidentialité et diminuer la latence de décision.
