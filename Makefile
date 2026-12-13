CXX      ?= g++
VARIANT  ?= baseline
BUG      ?=
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -Iinclude
LDFLAGS  ?=

ifeq ($(VARIANT),baseline)
  VARFLAGS := -DVARIANT_BASELINE
else ifeq ($(VARIANT),reference)
  VARFLAGS := -DVARIANT_REFERENCE
else ifeq ($(VARIANT),upper)
  VARFLAGS := -DVARIANT_UPPER
else
  $(error VARIANT must be baseline, reference, or upper)
endif

ifneq ($(BUG),)
  BUGUPPER := $(shell printf '%s' '$(BUG)' | tr '[:lower:]' '[:upper:]')
  BUGFLAGS := -DBUG_$(BUGUPPER)
endif

TARGET := build/stencil_$(VARIANT)
SRC    := src/w1_io.cpp src/w2_layout.cpp src/w3_stencil.cpp \
          src/w4_boundary.cpp src/w5_temporal.cpp

.PHONY: all clean
all: $(TARGET)

$(TARGET): $(SRC) include/stencil.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(VARFLAGS) $(BUGFLAGS) $(SRC) -o $@ $(LDFLAGS)

clean:
	rm -f build/stencil_baseline build/stencil_reference build/stencil_upper
