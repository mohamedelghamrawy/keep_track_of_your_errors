.PHONY: all clean

TARGET      = leak_mldsa-44.so
PQCLEAN     = PQClean/crypto_sign/ml-dsa-44/clean
COMMON      = PQClean/common
PQCLEAN_LIB = $(PQCLEAN)/libml-dsa-44_clean.so
SOURCES     = sign_leak.c

CPPFLAGS += -I$(PQCLEAN) -I$(COMMON)
CFLAGS   += -O3 -fPIC -Wall -Wextra -Wpedantic \
            -Wredundant-decls -std=c99 -pthread

ifeq ($(shell uname -s),Darwin)
LDFLAGS  += -shared -Wl,-rpath,@loader_path/$(PQCLEAN)
else
LDFLAGS  += -shared -Wl,-rpath,'$$ORIGIN/$(PQCLEAN)'
endif

all: $(TARGET)

$(TARGET): $(SOURCES) $(PQCLEAN_LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -o $@ $(SOURCES) \
		-L$(PQCLEAN) -lml-dsa-44_clean $(LDLIBS)

clean:
	$(RM) $(TARGET)
