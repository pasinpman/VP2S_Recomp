package com.vp2s.silmeria;

import android.os.Bundle;
import android.system.ErrnoException;
import android.system.Os;
import android.util.Log;
import android.view.InputDevice;
import android.view.KeyEvent;

import org.libsdl.app.SDLActivity;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The game: SDL's activity running libmain.so's SDL_main (bozo/main.cpp) as the PC runner's --window mode.
 *
 * The player's own files live in the app's folder on shared storage, /sdcard/Android/data/com.vp2s.silmeria/files/:
 * the disc image (silmeria.iso) and the build output the PC pipeline made from it (build_usa/, see android/README.md).
 * Nothing of the game is in the APK.
 */
public class SilmeriaActivity extends SDLActivity {
    private static final String TAG = "vp2s";

    private File dataFolder() {
        File external = getExternalFilesDir(null);
        return external != null ? external : getFilesDir();
    }

    private File isoFile() {
        File folder = dataFolder();
        File[] found = folder.listFiles((dir, name) -> name.toLowerCase().endsWith(".iso"));
        if (found != null && found.length > 0)
            return found[0];
        return new File(folder, "silmeria.iso");
    }

    // What the runner needs to know before it starts: where its images are, and the user folder (settings, saves, logs)
    // the engine keeps under XDG_DATA_HOME on non-Windows hosts.
    private Map<String, String> environment() {
        File data = dataFolder();
        Map<String, String> env = new LinkedHashMap<>();
        env.put("VP2S_BOZO_IMAGES_DIR", new File(data, "build_usa/bozo/images").getAbsolutePath());
        env.put("XDG_DATA_HOME", new File(data, "user").getAbsolutePath());
        env.put("XDG_CONFIG_HOME", new File(data, "user").getAbsolutePath());
        env.put("HOME", data.getAbsolutePath());
        // env.txt in the data folder: NAME=VALUE lines, the PC runner's diagnostic switches (VP2S_*, PS2X_*).
        File extra = new File(data, "env.txt");
        if (extra.isFile()) {
            try (BufferedReader in = new BufferedReader(new FileReader(extra))) {
                for (String line; (line = in.readLine()) != null;) {
                    line = line.trim();
                    int eq = line.indexOf('=');
                    if (eq > 0 && !line.startsWith("#"))
                        env.put(line.substring(0, eq).trim(), line.substring(eq + 1).trim());
                }
            } catch (IOException e) {
                Log.e(TAG, "env.txt: " + e);
            }
        }
        return env;
    }

    private static void setEnv(String name, String value) {
        try {
            Os.setenv(name, value, true);
        } catch (ErrnoException e) {
            Log.e(TAG, "setenv " + name + ": " + e);
        }
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        // Set here before SDLActivity loads libmain.so, and passed again as --env (getArguments).
        for (Map.Entry<String, String> e : environment().entrySet())
            setEnv(e.getKey(), e.getValue());
        Log.i(TAG, "data folder " + dataFolder() + ", disc " + isoFile());
        super.onCreate(savedInstanceState);
    }

    // A handheld's Back / Return key on its gamepad (Odin 3: the pad sends KEYCODE_BACK) would reach the game as
    // Select, which the game already has. Send it as the pad's Guide button instead, which opens the runner's own
    // settings window, like the middle button on a PC controller.
    @Override
    public boolean dispatchKeyEvent(KeyEvent event) {
        if (event.getKeyCode() == KeyEvent.KEYCODE_BACK
                && (event.getSource() & (InputDevice.SOURCE_GAMEPAD | InputDevice.SOURCE_JOYSTICK)) != 0) {
            event = new KeyEvent(event.getDownTime(), event.getEventTime(), event.getAction(), KeyEvent.KEYCODE_BUTTON_MODE,
                    event.getRepeatCount(), event.getMetaState(), event.getDeviceId(), event.getScanCode(),
                    event.getFlags(), event.getSource());
        }
        return super.dispatchKeyEvent(event);
    }

    @Override
    protected String[] getLibraries() {
        return new String[] { "main" }; // SDL3 is linked into libmain.so
    }

    @Override
    protected String[] getArguments() {
        List<String> args = new ArrayList<>();
        for (Map.Entry<String, String> e : environment().entrySet()) {
            args.add("--env");
            args.add(e.getKey() + "=" + e.getValue());
        }
        // args.txt in the data folder: the runner's own options in place of --window (a headless run, --frames N, ...).
        File custom = new File(dataFolder(), "args.txt");
        boolean replaced = false;
        if (custom.isFile()) {
            try (BufferedReader in = new BufferedReader(new FileReader(custom))) {
                for (String line; (line = in.readLine()) != null;)
                    for (String token : line.trim().split("\\s+"))
                        if (!token.isEmpty()) {
                            args.add(token);
                            replaced = true;
                        }
            } catch (IOException e) {
                Log.e(TAG, "args.txt: " + e);
            }
        }
        if (!replaced)
            args.add("--window");
        args.add("--iso");
        args.add(isoFile().getAbsolutePath());
        return args.toArray(new String[0]);
    }
}
