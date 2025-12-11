import speech_recognition as sr

r = sr.Recognizer()
full_text = ""

def live_and_transcript():
    global full_text

    with sr.Microphone() as source:
        print("Adjusting for background noise... Please wait.")
        r.adjust_for_ambient_noise(source)

        print("\n🎤 Listening... Speak now! (Press Ctrl+C to stop)\n")

        try:
            while True:
                # Listen in chunks for live feedback + transcript
                audio = r.listen(source, phrase_time_limit=8)

                try:
                    text = r.recognize_google(audio)

                    # Print live
                    print("You said:", text)

                    # Add to final transcript
                    full_text += text + " "

                except sr.UnknownValueError:
                    print("Could not understand.")
                except sr.RequestError:
                    print("API unavailable.")

        except KeyboardInterrupt:
            print("\n\n🛑 Stopped by user.\n")

    print("------------- FINAL TRANSCRIPT -------------")
    print(full_text)
    print("---------------------------------------------")

if __name__ == "__main__":
    live_and_transcript()